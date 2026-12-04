--!nonstrict
-- Wi-Fi & DNS Inspector — background singleton service.
-- Polls default route (`ip -j route get 1.1.1.1`), NetworkManager connection/profile/Wi-Fi info,
-- and systemd-resolved status (`resolvectl status <dev>`). Never caches Wi-Fi PSKs on disk/state;
-- switches DNS presets via `nmcli con mod` + `nmcli device reapply` without dropping Wi-Fi.

local STATE_KEY = "wifi_dns_state"
local REQUEST_KEY = "wifi_dns_request"

local PRESETS = {
    { id = "default",    label = "Auto (ISP)",  ip = "",                              glyph = "router" },
    { id = "cloudflare", label = "Cloudflare",  ip = "1.1.1.1 1.0.0.1",               glyph = "cloud" },
    { id = "google",     label = "Google",      ip = "8.8.8.8 8.8.4.4",               glyph = "brand-google" },
    { id = "quad9",      label = "Quad9",       ip = "9.9.9.9 149.112.112.112",       glyph = "lock" },
    { id = "adguard",    label = "AdGuard",     ip = "94.140.14.14 94.140.15.15",     glyph = "shield-check" },
}

local CUSTOM_KEYS = { "custom_1", "custom_2", "custom_3" }

local snapshot = {
    available = false,
    switching = false,
    error = nil,
    connection = nil,
    wifi = nil,
    dns = nil,
    presets = {},
    nonce = 0,
}

local pollTicks = 0
local pollInFlight = false
local switching = false
local nmcliMissing = false

local function tr(key, subst)
    return noctalia.tr(key, subst)
end

local function trim(s)
    if type(s) ~= "string" then
        return ""
    end
    return (s:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function isValidIpv4(ip)
    local a, b, c, d = ip:match("^(%d+)%.(%d+)%.(%d+)%.(%d+)$")
    if a == nil then
        return false
    end
    for _, part in ipairs({ a, b, c, d }) do
        if #part > 3 or tonumber(part) > 255 then
            return false
        end
    end
    return true
end

local function validDnsSpec(spec)
    local count = 0
    for token in spec:gmatch("%S+") do
        count += 1
        if count > 2 or not isValidIpv4(token) then
            return false
        end
    end
    return count > 0
end

local function nmcli(...)
    return { "env", "LC_ALL=C", "nmcli", ... }
end

local function pollSeconds()
    local val = tonumber(noctalia.getConfig("poll_seconds")) or 10
    return math.max(2, math.floor(val))
end

local function buildPresetList()
    local list = {}
    for _, p in ipairs(PRESETS) do
        table.insert(list, p)
    end
    for _, key in ipairs(CUSTOM_KEYS) do
        local raw = noctalia.getConfig(key)
        if type(raw) == "string" and trim(raw) ~= "" then
            local name, spec = raw:match("^([^=]*)=(.*)$")
            name = trim(name or "")
            spec = trim(spec or "")
            if name ~= "" and validDnsSpec(spec) then
                table.insert(list, {
                    id = "custom:" .. name,
                    label = name,
                    ip = spec,
                    glyph = "server",
                })
            end
        end
    end
    return list
end

local function publish()
    snapshot.nonce = (snapshot.nonce or 0) + 1
    snapshot.switching = switching
    snapshot.presets = buildPresetList()
    noctalia.state.set(STATE_KEY, snapshot)
end

local function parseRouteDev(stdout)
    local ok, decoded = pcall(noctalia.json.decode, stdout or "")
    if ok and type(decoded) == "table" and type(decoded[1]) == "table" then
        return decoded[1].dev, decoded[1].prefsrc, decoded[1].gateway
    end
    return nil, nil, nil
end

local function pickActiveConnection(stdout, preferredDev)
    local best = nil
    local fallback = nil
    for line in (stdout or ""):gmatch("[^\n]+") do
        local kind, dev, uuid, name = line:match("^([^:]*):([^:]*):([^:]*):(.*)$")
        if uuid and uuid ~= "" and kind ~= "loopback" then
            local row = { kind = kind, device = dev, uuid = uuid, name = name }
            if preferredDev and dev == preferredDev then
                return row
            end
            if kind == "802-11-wireless" or kind == "802-3-ethernet" then
                if best == nil then
                    best = row
                end
            elseif fallback == nil then
                fallback = row
            end
        end
    end
    return best or fallback
end

local function parseDevShow(stdout)
    local out = {
        state = "",
        ipv4 = {},
        gateway4 = "",
        dns4 = {},
        ipv6 = {},
        dns6 = {},
    }
    for line in (stdout or ""):gmatch("[^\n]+") do
        local key, val = line:match("^([^:]+):(.*)$")
        if key and val then
            val = trim(val)
            if val ~= "" and val ~= "--" then
                if key == "GENERAL.STATE" then
                    out.state = val
                elseif key:match("^IP4%.ADDRESS") then
                    table.insert(out.ipv4, val)
                elseif key == "IP4.GATEWAY" then
                    out.gateway4 = val
                elseif key:match("^IP4%.DNS") then
                    table.insert(out.dns4, val)
                elseif key:match("^IP6%.ADDRESS") then
                    table.insert(out.ipv6, val)
                elseif key:match("^IP6%.DNS") then
                    table.insert(out.dns6, val)
                end
            end
        end
    end
    return out
end

local function parseActiveWifi(stdout)
    for line in (stdout or ""):gmatch("[^\n]+") do
        local active, signal, freq, rate, sec, ssid = line:match("^([^:]*):([^:]*):([^:]*):([^:]*):([^:]*):(.*)$")
        if active == "yes" then
            local freqNum = tonumber((freq or ""):match("(%d+)")) or 0
            local band = ""
            if freqNum >= 5925 then
                band = "6 GHz"
            elseif freqNum >= 4900 then
                band = "5 GHz"
            elseif freqNum > 0 then
                band = "2.4 GHz"
            end
            return {
                ssid = trim(ssid),
                signal = tonumber(signal) or 0,
                freq = trim(freq),
                band = band,
                rate = trim(rate),
                security = trim(sec),
            }
        end
    end
    return nil
end

local function parseResolvectl(stdout)
    local res = {
        currentDns = "",
        servers = {},
        fallback = {},
        scopes = "",
        protocols = "",
        dot = "Off",
        dnssec = "Unknown",
        domains = {},
    }
    local contField = nil
    for line in (stdout or ""):gmatch("[^\n]+") do
        local key, val = line:match("^%s*([A-Za-z0-9 %.-]+):%s*(.*)$")
        if key and (key == "Current DNS Server" or key == "DNS Servers" or key == "Fallback DNS Servers"
            or key == "Current Scopes" or key == "Protocols" or key == "DNS Domain" or key == "DNSSEC") then
            val = trim(val)
            contField = nil
            if key == "Current DNS Server" then
                res.currentDns = val
            elseif key == "DNS Servers" then
                for tok in val:gmatch("%S+") do
                    table.insert(res.servers, tok)
                end
                contField = "servers"
            elseif key == "Fallback DNS Servers" then
                for tok in val:gmatch("%S+") do
                    table.insert(res.fallback, tok)
                end
                contField = "fallback"
            elseif key == "Current Scopes" then
                res.scopes = val
            elseif key == "DNS Domain" then
                for tok in val:gmatch("%S+") do
                    table.insert(res.domains, tok)
                end
                contField = "domains"
            elseif key == "Protocols" then
                res.protocols = val
                if val:find("%+DNSOverTLS", 1, false) then
                    res.dot = "Yes"
                elseif val:find("DNSOverTLS=opportunistic", 1, true) then
                    res.dot = "Opportunistic"
                elseif val:find("%-DNSOverTLS", 1, false) then
                    res.dot = "No"
                end
                local dnssecVal = val:match("DNSSEC=([^%s]+)")
                if dnssecVal then
                    res.dnssec = dnssecVal
                end
            end
        elseif contField ~= nil then
            local trimmed = trim(line)
            if trimmed == "" or trimmed:match("^Link ") or trimmed == "Global" then
                contField = nil
            else
                local target = res[contField]
                for tok in trimmed:gmatch("%S+") do
                    table.insert(target, tok)
                end
            end
        end
    end
    return res
end

local function matchPreset(profileDns, ignoreAuto)
    if ignoreAuto ~= "yes" and trim(profileDns) == "" then
        return PRESETS[1] -- Auto (ISP)
    end
    local normalized = trim(profileDns):gsub("[,;]+", " "):gsub("%s+", " ")
    for _, preset in ipairs(buildPresetList()) do
        if preset.id ~= "default" and preset.ip == normalized then
            return preset
        end
    end
    return {
        id = "custom_manual",
        label = tr("mode_custom", { ip = normalized ~= "" and normalized or tr("none") }),
        ip = normalized,
        glyph = "world",
    }
end

local function pollNow()
    if nmcliMissing or pollInFlight then
        return
    end
    pollInFlight = true

    noctalia.runAsync({ "ip", "-j", "route", "get", "1.1.1.1" }, function(routeRes)
        local routeDev, routeSrc, routeGw = parseRouteDev(routeRes.stdout)
        noctalia.runAsync(nmcli("-t", "-f", "TYPE,DEVICE,UUID,NAME", "connection", "show", "--active"), function(conRes)
            local con = pickActiveConnection(conRes.stdout, routeDev)
            if con == nil then
                snapshot.available = false
                snapshot.error = tr("err_no_connection")
                snapshot.connection = nil
                snapshot.wifi = nil
                snapshot.dns = nil
                pollInFlight = false
                publish()
                return
            end

            local devName = con.device ~= "" and con.device or (routeDev or "")
            local isWifi = (con.kind == "802-11-wireless")

            noctalia.runAsync(
                nmcli("-t", "-f", "GENERAL.STATE,IP4.ADDRESS,IP4.GATEWAY,IP4.DNS,IP6.ADDRESS,IP6.DNS", "dev", "show", devName),
                function(devRes)
                    local devInfo = parseDevShow(devRes.stdout)
                    if #devInfo.ipv4 == 0 and routeSrc and routeSrc ~= "" then
                        table.insert(devInfo.ipv4, routeSrc)
                    end
                    if devInfo.gateway4 == "" and routeGw and routeGw ~= "" then
                        devInfo.gateway4 = routeGw
                    end

                    noctalia.runAsync(
                        nmcli("-t", "-g", "ipv4.dns,ipv4.ignore-auto-dns,ipv4.dns-search,ipv6.dns,ipv6.ignore-auto-dns", "connection", "show", "uuid", con.uuid),
                        function(profRes)
                            local pLines = {}
                            for line in ((profRes.stdout or "") .. "\n"):gmatch("(.-)\n") do
                                table.insert(pLines, trim(line))
                            end
                            local cfgDns4 = pLines[1] or ""
                            local ignoreAuto4 = pLines[2] or "no"
                            local cfgSearch4 = pLines[3] or ""
                            local cfgDns6 = pLines[4] or ""

                            local function finishWithResolved(resolvStdout, wifiStdout)
                                local resInfo = parseResolvectl(resolvStdout)
                                local wifiInfo = isWifi and parseActiveWifi(wifiStdout) or nil
                                local activePreset = matchPreset(cfgDns4, ignoreAuto4)

                                snapshot.available = true
                                snapshot.error = nil
                                snapshot.connection = {
                                    uuid = con.uuid,
                                    name = con.name,
                                    device = devName,
                                    kind = isWifi and "wifi" or (con.kind == "802-3-ethernet" and "ethernet" or con.kind),
                                    ipv4 = devInfo.ipv4,
                                    gateway4 = devInfo.gateway4,
                                    ipv6 = devInfo.ipv6,
                                }
                                snapshot.wifi = wifiInfo
                                snapshot.dns = {
                                    preset = activePreset,
                                    profileDns4 = cfgDns4,
                                    profileDns6 = cfgDns6,
                                    ignoreAuto4 = (ignoreAuto4 == "yes"),
                                    searchDomains = cfgSearch4 ~= "" and cfgSearch4 or table.concat(resInfo.domains, ", "),
                                    runtimeDns4 = devInfo.dns4,
                                    runtimeDns6 = devInfo.dns6,
                                    currentServer = resInfo.currentDns ~= "" and resInfo.currentDns or (devInfo.dns4[1] or ""),
                                    resolvedServers = #resInfo.servers > 0 and resInfo.servers or devInfo.dns4,
                                    fallbackServers = resInfo.fallback,
                                    dot = resInfo.dot,
                                    dnssec = resInfo.dnssec,
                                    scopes = resInfo.scopes,
                                }
                                pollInFlight = false
                                publish()
                            end

                            local resolvCmd = devName ~= "" and { "env", "LC_ALL=C", "resolvectl", "status", devName }
                                or { "env", "LC_ALL=C", "resolvectl", "status" }

                            noctalia.runAsync(resolvCmd, function(rRes)
                                local rOut = rRes.exitCode == 0 and (rRes.stdout or "") or ""
                                if isWifi then
                                    noctalia.runAsync(
                                        nmcli("-t", "-f", "ACTIVE,SIGNAL,FREQ,RATE,SECURITY,SSID", "dev", "wifi", "list", "--rescan", "no"),
                                        function(wRes)
                                            finishWithResolved(rOut, wRes.stdout or "")
                                        end,
                                        4000
                                    )
                                else
                                    finishWithResolved(rOut, "")
                                end
                            end, 3000)
                        end,
                        3000
                    )
                end,
                3000
            )
        end, 3000)
    end, 2000)
end

local function applyDns(entry)
    if switching or snapshot.connection == nil or snapshot.connection.uuid == nil then
        return
    end
    local uuid = snapshot.connection.uuid
    local dev = snapshot.connection.device
    switching = true
    publish()

    local modCmd
    if entry.id == "default" or trim(entry.ip or "") == "" then
        modCmd = nmcli("con", "mod", "uuid", uuid, "ipv4.dns", "", "ipv4.ignore-auto-dns", "no")
    else
        modCmd = nmcli("con", "mod", "uuid", uuid, "ipv4.dns", entry.ip, "ipv4.ignore-auto-dns", "yes")
    end

    noctalia.runAsync(modCmd, function(modRes)
        if modRes.exitCode ~= 0 then
            switching = false
            local msg = trim(modRes.stderr ~= "" and modRes.stderr or modRes.stdout)
            noctalia.notifyError(tr("title"), tr("err_switch_failed", { msg = msg }))
            publish()
            return
        end

        local applyCmd = (dev and dev ~= "") and nmcli("device", "reapply", dev) or nmcli("con", "up", "uuid", uuid)
        noctalia.runAsync(applyCmd, function(appRes)
            if appRes.exitCode ~= 0 and dev and dev ~= "" then
                noctalia.runAsync(nmcli("con", "up", "uuid", uuid), function()
                    switching = false
                    noctalia.notify(tr("title"), tr("notify_dns_changed", { label = entry.label }))
                    pollNow()
                end, 6000)
                return
            end
            switching = false
            noctalia.notify(tr("title"), tr("notify_dns_changed", { label = entry.label }))
            pollNow()
        end, 4000)
    end, 4000)
end

local handledNonce = 0
do
    local prev = noctalia.state.get(REQUEST_KEY)
    if type(prev) == "table" and type(prev.nonce) == "number" then
        handledNonce = prev.nonce
    end
end

noctalia.state.watch(REQUEST_KEY, function(req)
    if type(req) ~= "table" or type(req.nonce) ~= "number" or req.nonce <= handledNonce then
        return
    end
    handledNonce = req.nonce
    if req.action == "refresh" then
        pollNow()
    elseif req.action == "apply_dns" and type(req.entry) == "table" then
        applyDns(req.entry)
    end
end)

function onIpc(event, _payload)
    if event == "refresh" or event == "poll" then
        pollNow()
    end
end

function onConfigChanged()
    publish()
    pollNow()
end

function onExit(_signal, reason)
    if reason ~= "reload" and switching then
        switching = false
        publish()
    end
end

function update()
    if nmcliMissing then
        return
    end
    pollTicks += 1
    if pollTicks >= pollSeconds() then
        pollTicks = 0
        pollNow()
    end
end

noctalia.setUpdateInterval(1000)
if not noctalia.commandExists("nmcli") then
    nmcliMissing = true
    snapshot.error = tr("status_no_nmcli")
    publish()
    noctalia.notifyError(tr("title"), tr("err_no_nmcli"))
else
    publish()
    pollNow()
end
