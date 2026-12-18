// Force YouTube server-side PREF cookie to Always Prefer AV1 (f7=100, remove f7=140)
// without breaking User-Agent / Sec-CH-UA consistency.
browser.webRequest.onBeforeSendHeaders.addListener(
  (details) => {
    for (const h of details.requestHeaders) {
      if (h.name.toLowerCase() === "cookie" && h.value.includes("PREF=")) {
        h.value = h.value.replace(/f7=\d+/g, "f7=100");
      }
    }
    return { requestHeaders: details.requestHeaders };
  },
  {
    urls: ["*://*.youtube.com/*", "*://youtube.com/*"]
  },
  ["blocking", "requestHeaders"]
);
