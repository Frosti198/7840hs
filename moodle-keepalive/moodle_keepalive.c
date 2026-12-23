#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <curl/curl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_FILE_SZ 16384
#define MAX_RESP_SZ 8192

struct RespBuf {
    char   data[MAX_RESP_SZ];
    size_t len;
};

static size_t write_cb(char *ptr, size_t size, size_t nmemb, void *userdata) {
    struct RespBuf *rb = (struct RespBuf *)userdata;
    size_t n = size * nmemb;
    size_t avail = (MAX_RESP_SZ - 1) - rb->len;
    if (n > avail) n = avail;
    if (n > 0) {
        memcpy(rb->data + rb->len, ptr, n);
        rb->len += n;
        rb->data[rb->len] = '\0';
    }
    return size * nmemb;
}

static int json_get_string(const char *json, const char *key, char *out, size_t out_sz) {
    char pat[128];
    int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pat)) return 0;

    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += plen;
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    if (*p != ':') return 0;
    p++;
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    if (*p != '"') return 0;
    p++;

    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_sz) {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case 'n': out[i++] = '\n'; break;
                case 'r': out[i++] = '\r'; break;
                case 't': out[i++] = '\t'; break;
                default:  out[i++] = *p;   break;
            }
            p++;
        } else {
            out[i++] = *p++;
        }
    }
    out[i] = '\0';
    return (i > 0);
}

static int response_is_ok(const char *resp) {
    const char *p = strstr(resp, "\"error\"");
    if (!p) return 0;
    p += 7;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != ':') return 0;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    return strncmp(p, "false", 5) == 0;
}

static void exec_python_fallback(int dry_run) {
    if (dry_run) {
        fprintf(stdout, "fallback: would exec python -m moodle_mcp.auth --keepalive\n");
        exit(2);
    }
    const char *home = getenv("HOME");
    char py_path[512];
    if (home && *home) {
        snprintf(py_path, sizeof(py_path),
                 "%s/\xd0\x9f\xd1\x80\xd0\xbe\xd0\xb5\xd0\xba\xd1\x82\xd1\x8b/moodle-mcp-server/.venv/bin/python",
                 home);
    } else {
        snprintf(py_path, sizeof(py_path),
                 "/home/erolox/\xd0\x9f\xd1\x80\xd0\xbe\xd0\xb5\xd0\xba\xd1\x82\xd1\x8b/moodle-mcp-server/.venv/bin/python");
    }
    char *const argv[] = {
        py_path,
        "-m",
        "moodle_mcp.auth",
        "--keepalive",
        NULL
    };
    execv(py_path, argv);
    perror("execv(python fallback)");
    exit(1);
}

int main(int argc, char **argv) {
    const char *session_override = NULL;
    int dry_run_fallback = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--session") == 0 && i + 1 < argc) {
            session_override = argv[++i];
        } else if (strcmp(argv[i], "--dry-run-fallback") == 0) {
            dry_run_fallback = 1;
        }
    }

    char session_path[512];
    if (session_override) {
        snprintf(session_path, sizeof(session_path), "%s", session_override);
    } else {
        const char *home = getenv("HOME");
        if (!home || !*home) exec_python_fallback(dry_run_fallback);
        snprintf(session_path, sizeof(session_path), "%s/.config/moodle-mcp/session.json", home);
    }

    FILE *fp = fopen(session_path, "rb");
    if (!fp) exec_python_fallback(dry_run_fallback);

    char json[MAX_FILE_SZ];
    size_t nread = fread(json, 1, sizeof(json) - 1, fp);
    fclose(fp);
    json[nread] = '\0';

    char moodle_session[512] = {0};
    char sesskey[256]        = {0};
    char user_name[256]      = "unknown";
    char base_url[512]       = "https://lms.astanait.edu.kz";

    if (!json_get_string(json, "moodle_session", moodle_session, sizeof(moodle_session)) ||
        !json_get_string(json, "sesskey", sesskey, sizeof(sesskey))) {
        exec_python_fallback(dry_run_fallback);
    }
    (void)json_get_string(json, "user_name", user_name, sizeof(user_name));

    const char *env_url = getenv("MOODLE_BASE_URL");
    if (env_url && *env_url) {
        snprintf(base_url, sizeof(base_url), "%s", env_url);
    } else {
        (void)json_get_string(json, "base_url", base_url, sizeof(base_url));
    }
    size_t ulen = strlen(base_url);
    while (ulen > 0 && base_url[ulen - 1] == '/') base_url[--ulen] = '\0';

    char url[1024];
    char cookie[640];
    snprintf(url, sizeof(url), "%s/lib/ajax/service.php?sesskey=%s&info=core_session_touch",
             base_url, sesskey);
    snprintf(cookie, sizeof(cookie), "MoodleSession=%s", moodle_session);

    static const char payload[] = "[{\"index\":0,\"methodname\":\"core_session_touch\",\"args\":{}}]";

    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL *curl = curl_easy_init();
    if (!curl) {
        curl_global_cleanup();
        exec_python_fallback(dry_run_fallback);
    }

    struct RespBuf rb;
    rb.len = 0;
    rb.data[0] = '\0';

    struct curl_slist *hdrs = NULL;
    hdrs = curl_slist_append(hdrs, "Content-Type: application/json");
    hdrs = curl_slist_append(hdrs, "Accept: application/json, text/javascript, text/html, */*; q=0.01");
    hdrs = curl_slist_append(hdrs, "X-Requested-With: XMLHttpRequest");

    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_1_1);
    curl_easy_setopt(curl, CURLOPT_USERAGENT,
                     "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36");
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)(sizeof(payload) - 1));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(curl, CURLOPT_COOKIE, cookie);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 20L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &rb);

    CURLcode res = curl_easy_perform(curl);
    long http_code = 0;
    if (res == CURLE_OK) {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    }

    curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);
    curl_global_cleanup();

    if (res == CURLE_OK && http_code == 200 && response_is_ok(rb.data)) {
        time_t now = time(NULL);
        struct tm gmt;
        gmtime_r(&now, &gmt);
        char ts[32];
        strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%SZ", &gmt);
        printf("[%s] Moodle session kept alive (user=%s)\n", ts, user_name);
        return 0;
    }

    exec_python_fallback(dry_run_fallback);
    return 1;
}
