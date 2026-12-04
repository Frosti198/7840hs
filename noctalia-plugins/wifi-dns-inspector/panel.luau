--!nonstrict
-- Wi-Fi & DNS Inspector — attached panel.
-- Displays active Wi-Fi/connection details, on-demand masked Wi-Fi password + copy + QR code,
-- full resolvectl + NetworkManager DNS state, quick no-drop DNS switcher, and dig/nslookup tester.

local STATE_KEY = "wifi_dns_state"
local REQUEST_KEY = "wifi_dns_request"

local snapshot = noctalia.state.get(STATE_KEY)

-- Ephemeral secret/UI state (never persisted; cleared on panel close)
local pwdVisible = false
local pwdValue = nil
local pwdStatus = nil
local pwdBusy = false
local pwdUuid = nil

local qrVisible = false
local qrBusy = false
local qrPath = nil

local lookupQuery = ""
local lookupBusy = false
local lookupResult = nil
local lookupError = nil
local lookupInitialized = false

local render

local function tr(key, subst)
    return noctalia.tr(key, subst)
end

local function trim(s)
    if type(s) ~= "string" then
        return ""
    end
    return (s:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function cleanupQrFile()
    if qrPath ~= nil then
        noctalia.removeFile(qrPath)
        qrPath = nil
    end
end

local function resetSecrets()
    pwdVisible = false
    pwdValue = nil
    pwdStatus = nil
    pwdBusy = false
    qrVisible = false
    qrBusy = false
    cleanupQrFile()
end

local function sendServiceRequest(action, extra)
    local prev = noctalia.state.get(REQUEST_KEY)
    local nonce = (type(prev) == "table" and tonumber(prev.nonce) or 0) + 1
    local payload = { nonce = nonce, action = action }
    if type(extra) == "table" then
        for k, v in pairs(extra) do
            payload[k] = v
        end
    end
    noctalia.state.set(REQUEST_KEY, payload)
end

local function escapeWifiQrField(s)
    return (s:gsub("\\", "\\\\"):gsub(";", "\\;"):gsub(",", "\\,"):gsub(":", "\\:"))
end

local function fetchPsk(onReady)
    local con = snapshot and snapshot.connection
    if con == nil or con.uuid == nil then
        return
    end
    if pwdValue ~= nil and pwdUuid == con.uuid then
        onReady(pwdValue)
        return
    end
    pwdBusy = true
    pwdStatus = nil
    render()

    noctalia.runAsync(
        { "env", "LC_ALL=C", "nmcli", "-s", "-g", "802-11-wireless-security.psk", "connection", "show", "uuid", con.uuid },
        function(res)
            pwdBusy = false
            local psk = trim(res.stdout or "")
            if psk ~= "" and psk ~= "--" then
                pwdUuid = con.uuid
                pwdValue = psk
                onReady(psk)
            else
                pwdValue = nil
                local sec = (snapshot and snapshot.wifi and snapshot.wifi.security) or ""
                if sec == "" or sec == "--" then
                    pwdStatus = tr("notify_open_net")
                else
                    pwdStatus = tr("notify_no_pwd")
                end
                render()
            end
        end,
        3000
    )
end

local function togglePasswordReveal()
    if pwdVisible then
        pwdVisible = false
        render()
        return
    end
    fetchPsk(function()
        pwdVisible = true
        render()
    end)
end

local function copyWifiPassword()
    fetchPsk(function(psk)
        noctalia.copyToClipboard(psk, "text/plain")
        noctalia.notify(tr("title"), tr("notify_pwd_copied"))
        render()
    end)
end

local function toggleQrCode()
    if qrVisible then
        qrVisible = false
        cleanupQrFile()
        render()
        return
    end
    local con = snapshot and snapshot.connection
    local wifi = snapshot and snapshot.wifi
    if con == nil then
        return
    end
    local ssid = (wifi and wifi.ssid ~= "" and wifi.ssid) or con.name or ""
    if ssid == "" then
        return
    end
    local sec = (wifi and wifi.security) or ""

    local function renderQrWithPsk(psk)
        local dataDir = noctalia.pluginDataDir()
        if not dataDir then
            qrBusy = false
            render()
            return
        end
        local outFile = dataDir .. "/wifi-qr.png"
        local encType = (psk == "" and (sec == "" or sec == "--")) and "nopass" or "WPA"
        local payload = string.format(
            "WIFI:T:%s;S:%s;P:%s;;",
            encType,
            escapeWifiQrField(ssid),
            escapeWifiQrField(psk)
        )
        qrBusy = true
        qrVisible = true
        render()
        noctalia.runAsync({ "qrencode", "-s", "6", "-m", "2", "-o", outFile, payload }, function(qRes)
            qrBusy = false
            if qRes.exitCode == 0 and noctalia.fileExists(outFile) then
                qrPath = outFile
            else
                qrVisible = false
            end
            render()
        end, 4000)
    end

    if sec == "" or sec == "--" then
        renderQrWithPsk("")
    else
        qrBusy = true
        qrVisible = true
        render()
        fetchPsk(function(psk)
            renderQrWithPsk(psk)
        end)
    end
end

local function runLookup()
    local domain = trim(lookupQuery)
    if domain == "" then
        domain = trim(noctalia.getConfig("dns_lookup_default") or "google.com")
        lookupQuery = domain
    end
    if domain == "" then
        return
    end

    local useDig = noctalia.commandExists("dig")
    local cmd = useDig
        and { "dig", "+time=3", "+tries=1", "+noall", "+answer", "+stats", domain }
        or { "nslookup", domain }

    lookupBusy = true
    lookupError = nil
    lookupResult = nil
    render()

    noctalia.runAsync(cmd, function(res)
        lookupBusy = false
        local out = trim(res.stdout or "")
        if res.timedOut or res.exitCode ~= 0 or out == "" then
            lookupError = tr("lookup_failed")
            render()
            return
        end

        if useDig then
            local answers = {}
            local queryTime = ""
            local serverLine = ""
            for line in out:gmatch("[^\n]+") do
                if line:match("^;; Query time:") then
                    queryTime = line:gsub("^;; ", "")
                elseif line:match("^;; SERVER:") then
                    serverLine = line:gsub("^;; SERVER:%s*", ""):match("([^%(]+)") or ""
                    serverLine = trim(serverLine)
                elseif not line:match("^;") and trim(line) ~= "" then
                    table.insert(answers, trim(line))
                end
            end
            if #answers == 0 then
                lookupError = tr("lookup_failed")
            else
                lookupResult = {
                    lines = answers,
                    meta = (serverLine ~= "" and tr("lookup_result_via", { server = serverLine }) or "")
                        .. (queryTime ~= "" and (" · " .. queryTime) or ""),
                }
            end
        else
            lookupResult = { lines = { out }, meta = "nslookup" }
        end
        render()
    end, 4000)
end

local function infoRow(labelText, valueText, keySuffix, extraChild)
    local children = {
        ui.label({ text = labelText, fontSize = 11, color = "on_surface_variant", width = 108 }),
        ui.label({
            text = (valueText ~= nil and valueText ~= "") and valueText or tr("none"),
            fontSize = 11,
            fontWeight = "medium",
            color = "on_surface",
            flexGrow = 1,
            maxLines = 2,
        }),
    }
    if extraChild ~= nil then
        table.insert(children, extraChild)
    end
    return ui.row({ key = "row-" .. keySuffix, align = "center", gap = 6 }, children)
end

render = function()
    local s = snapshot
    local items = {}

    -- Header
    table.insert(items, ui.row({ key = "hdr", align = "center", gap = 8 }, {
        ui.glyph({ name = "wifi", size = 18, color = "primary" }),
        ui.label({ text = tr("title"), fontSize = 14, fontWeight = "bold", color = "on_surface", flexGrow = 1 }),
        ui.button({
            key = "btn-refresh",
            glyph = "refresh",
            variant = "ghost",
            controlSize = "sm",
            tooltip = tr("btn_refresh"),
            onClick = function()
                sendServiceRequest("refresh")
            end,
        }),
        ui.button({
            key = "btn-nm-settings",
            glyph = "settings",
            variant = "ghost",
            controlSize = "sm",
            tooltip = tr("btn_network_tab"),
            onClick = function()
                noctalia.runAsync({ "noctalia", "msg", "panel-toggle", "control-center", "network" }, function() end, 2000)
            end,
        }),
    }))

    if type(s) ~= "table" or s.available ~= true or s.connection == nil then
        table.insert(items, ui.label({
            key = "offline",
            text = (s and s.error) or tr("status_offline"),
            fontSize = 12,
            color = "error",
        }))
        panel.render(ui.column({ padding = 14, gap = 10, align = "stretch" }, items))
        return
    end

    local con = s.connection
    local wifi = s.wifi
    local dns = s.dns or {}

    if pwdUuid ~= nil and pwdUuid ~= con.uuid then
        pwdUuid = con.uuid
        resetSecrets()
    end

    -- Section 1: Wi-Fi & Password
    local wifiRows = {
        ui.label({ key = "s1-title", text = tr("section_wifi"), fontSize = 12, fontWeight = "semibold", color = "primary" }),
    }
    local netName = (wifi and wifi.ssid ~= "" and wifi.ssid) or con.name
    table.insert(wifiRows, infoRow(tr("lbl_network"), netName, "ssid"))
    table.insert(wifiRows, infoRow(tr("lbl_interface"), con.device, "dev"))

    if wifi ~= nil then
        local sigParts = { tostring(wifi.signal) .. "%" }
        if wifi.band ~= "" then table.insert(sigParts, wifi.band) end
        if wifi.freq ~= "" then table.insert(sigParts, wifi.freq) end
        if wifi.rate ~= "" then table.insert(sigParts, wifi.rate) end
        table.insert(wifiRows, infoRow(tr("lbl_signal"), table.concat(sigParts, " · "), "sig"))
        table.insert(wifiRows, infoRow(tr("lbl_security"), wifi.security, "sec"))
    end

    local ipText = (con.ipv4 and #con.ipv4 > 0) and con.ipv4[1] or tr("none")
    if con.gateway4 and con.gateway4 ~= "" then
        ipText = ipText .. "  /  " .. con.gateway4
    end
    table.insert(wifiRows, infoRow(tr("lbl_ip"), ipText, "ip"))

    if con.kind == "wifi" then
        local masked = (pwdVisible and pwdValue ~= nil) and pwdValue or (pwdStatus or "••••••••••••")
        local pwdControls = ui.row({ key = "pwd-btns", gap = 4, align = "center" }, {
            ui.button({
                key = "btn-reveal",
                glyph = pwdVisible and "eye-off" or "eye",
                variant = "outline",
                controlSize = "sm",
                enabled = not pwdBusy,
                tooltip = tr(pwdVisible and "btn_hide" or "btn_show"),
                onClick = togglePasswordReveal,
            }),
            ui.button({
                key = "btn-copy-pwd",
                glyph = "copy",
                variant = "outline",
                controlSize = "sm",
                enabled = not pwdBusy,
                tooltip = tr("btn_copy"),
                onClick = copyWifiPassword,
            }),
            ui.button({
                key = "btn-qr",
                glyph = "qrcode",
                variant = qrVisible and "primary" or "outline",
                controlSize = "sm",
                enabled = not qrBusy,
                tooltip = tr(qrVisible and "btn_qr_hide" or "btn_qr"),
                onClick = toggleQrCode,
            }),
        })
        table.insert(wifiRows, infoRow(tr("lbl_password"), masked, "pwd", pwdControls))

        if qrVisible then
            if qrBusy then
                table.insert(wifiRows, ui.label({ key = "qr-busy", text = tr("status_loading"), fontSize = 11, color = "secondary" }))
            elseif qrPath ~= nil and noctalia.fileExists(qrPath) then
                table.insert(wifiRows, ui.column({
                    key = "qr-box",
                    align = "center",
                    gap = 6,
                    padding = 8,
                    fill = "surface",
                    radius = 8,
                }, {
                    ui.image({ key = "qr-img", path = qrPath, width = 148, height = 148, radius = 6 }),
                    ui.label({ key = "qr-cap", text = tr("qr_caption", { ssid = netName }), fontSize = 11, color = "on_surface_variant" }),
                }))
            end
        end
    end

    table.insert(items, ui.column({
        key = "card-wifi",
        gap = 6,
        padding = 10,
        fill = "surface_container",
        radius = 10,
        align = "stretch",
    }, wifiRows))

    -- Section 2: DNS Details
    local activeServersText = (dns.resolvedServers and #dns.resolvedServers > 0)
        and table.concat(dns.resolvedServers, ", ")
        or tr("none")
    local currentText = (dns.currentServer and dns.currentServer ~= "") and dns.currentServer or tr("none")
    if activeServersText ~= tr("none") and activeServersText ~= currentText then
        currentText = currentText .. "  (" .. activeServersText .. ")"
    end
    local presetLabel = (dns.preset and dns.preset.label) or tr("mode_isp")
    local fallbackText = (dns.fallbackServers and #dns.fallbackServers > 0)
        and table.concat(dns.fallbackServers, ", ")
        or tr("none")

    local copyDnsBtn = ui.button({
        key = "btn-copy-dns",
        glyph = "copy",
        variant = "ghost",
        controlSize = "sm",
        tooltip = tr("btn_copy"),
        onClick = function()
            local summary = string.format(
                "Connection: %s (%s)\nIP: %s | Gateway: %s\nDNS Mode: %s\nCurrent DNS: %s\nServers: %s\nDoT: %s | DNSSEC: %s\nScopes: %s",
                netName,
                con.device or "",
                (con.ipv4 and con.ipv4[1]) or "-",
                con.gateway4 or "-",
                presetLabel,
                dns.currentServer or "-",
                activeServersText,
                dns.dot or "-",
                dns.dnssec or "-",
                dns.scopes or "-"
            )
            noctalia.copyToClipboard(summary, "text/plain")
            noctalia.notify(tr("title"), tr("notify_dns_copied"))
        end,
    })

    table.insert(items, ui.column({
        key = "card-dns",
        gap = 6,
        padding = 10,
        fill = "surface_container",
        radius = 10,
        align = "stretch",
    }, {
        ui.row({ key = "s2-hdr", align = "center" }, {
            ui.label({ text = tr("section_dns"), fontSize = 12, fontWeight = "semibold", color = "primary", flexGrow = 1 }),
            copyDnsBtn,
        }),
        infoRow(tr("lbl_active_dns"), currentText, "dns-cur"),
        infoRow(tr("lbl_profile_dns"), presetLabel, "dns-mode"),
        infoRow(tr("lbl_fallback_dns"), fallbackText, "dns-fb"),
        infoRow(tr("lbl_dot"), (dns.dot or "—") .. "  ·  " .. tr("lbl_dnssec") .. ": " .. (dns.dnssec or "—"), "dns-sec"),
        infoRow(tr("lbl_scopes"), dns.scopes, "dns-scopes"),
        infoRow(tr("lbl_search"), dns.searchDomains, "dns-search"),
    }))

    -- Section 3: Quick DNS Switcher
    local switchChildren = {
        ui.label({ key = "s3-title", text = tr("section_switch"), fontSize = 12, fontWeight = "semibold", color = "primary" }),
    }
    if s.switching == true then
        table.insert(switchChildren, ui.label({ key = "sw-busy", text = tr("status_switching"), fontSize = 11, color = "secondary" }))
    end
    local presets = s.presets or {}
    local activeId = dns.preset and dns.preset.id or ""
    for _, preset in ipairs(presets) do
        local isCurrent = (preset.id == activeId)
        local title = preset.label
        if preset.ip ~= "" then
            title = title .. "  ·  " .. preset.ip
        end
        table.insert(switchChildren, ui.button({
            key = "preset-" .. preset.id,
            glyph = preset.glyph,
            text = title,
            variant = isCurrent and "primary" or "ghost",
            contentAlign = "start",
            controlSize = "sm",
            enabled = (s.switching ~= true),
            onClick = function()
                sendServiceRequest("apply_dns", { entry = preset })
            end,
        }))
    end

    table.insert(items, ui.column({
        key = "card-switch",
        gap = 4,
        padding = 10,
        fill = "surface_container",
        radius = 10,
        align = "stretch",
    }, switchChildren))

    -- Section 4: DNS Lookup Tester
    local lookupChildren = {
        ui.label({ key = "s4-title", text = tr("section_lookup"), fontSize = 12, fontWeight = "semibold", color = "primary" }),
        ui.row({ key = "s4-row", gap = 6, align = "center" }, {
            ui.input({
                key = "lookup-input",
                value = lookupQuery,
                placeholder = tr("lookup_placeholder"),
                controlSize = "sm",
                flexGrow = 1,
                onChange = function(val)
                    lookupQuery = val
                end,
                onSubmit = function(val)
                    lookupQuery = val
                    runLookup()
                end,
            }),
            ui.button({
                key = "lookup-btn",
                text = tr("btn_test"),
                glyph = "search",
                variant = "primary",
                controlSize = "sm",
                enabled = not lookupBusy,
                onClick = runLookup,
            }),
        }),
    }
    if lookupBusy then
        table.insert(lookupChildren, ui.label({ key = "lk-busy", text = tr("lookup_busy"), fontSize = 11, color = "secondary" }))
    elseif lookupError ~= nil then
        table.insert(lookupChildren, ui.label({ key = "lk-err", text = lookupError, fontSize = 11, color = "error" }))
    elseif lookupResult ~= nil then
        if lookupResult.meta ~= "" then
            table.insert(lookupChildren, ui.label({ key = "lk-meta", text = lookupResult.meta, fontSize = 10, color = "on_surface_variant" }))
        end
        table.insert(lookupChildren, ui.label({
            key = "lk-ans",
            text = table.concat(lookupResult.lines, "\n"),
            fontSize = 11,
            color = "on_surface",
            maxLines = 6,
        }))
    end

    table.insert(items, ui.column({
        key = "card-lookup",
        gap = 6,
        padding = 10,
        fill = "surface_container",
        radius = 10,
        align = "stretch",
    }, lookupChildren))

    panel.render(ui.scroll({ padding = 12, gap = 10, align = "stretch", flexGrow = 1 }, items))
end

noctalia.state.watch(STATE_KEY, function(val)
    if type(val) == "table" then
        snapshot = val
        render()
    end
end)

function onOpen()
    snapshot = noctalia.state.get(STATE_KEY)
    if not lookupInitialized then
        lookupQuery = trim(noctalia.getConfig("dns_lookup_default") or "google.com")
        lookupInitialized = true
    end
    sendServiceRequest("refresh")
    render()
end

function onClose()
    resetSecrets()
end

function onExit()
    resetSecrets()
end

render()
