--!nonstrict
-- Wi-Fi & DNS Inspector — top bar widget.
-- Left click toggles our Wi-Fi/DNS panel; right click opens Noctalia's Control Center Network tab
-- (configured via [widget.actions] in plugin.toml).

local STATE_KEY = "wifi_dns_state"
local snapshot = noctalia.state.get(STATE_KEY)

local function tr(key, subst)
    return noctalia.tr(key, subst)
end

local function signalGlyph(signal)
    local s = tonumber(signal) or 0
    if s >= 70 then
        return "wifi"
    elseif s >= 40 then
        return "wifi-2"
    elseif s > 0 then
        return "wifi-1"
    end
    return "wifi"
end

local function render()
    local s = snapshot
    if type(s) ~= "table" or (s.available ~= true and s.error == nil) then
        barWidget.setGlyph("wifi")
        barWidget.setGlyphColor("on_surface_variant")
        barWidget.setText("")
        barWidget.setTooltip(tr("status_loading"))
        return
    end

    if s.available ~= true or s.connection == nil then
        barWidget.setGlyph("wifi-off")
        barWidget.setGlyphColor("error")
        barWidget.setColor("error")
        barWidget.setText("")
        barWidget.setTooltip(s.error or tr("status_offline"))
        return
    end

    local con = s.connection
    local wifi = s.wifi
    local dns = s.dns or {}
    local preset = dns.preset or {}
    local isCustomDns = (preset.id ~= nil and preset.id ~= "default")

    local glyph = "plug-connected"
    local connLabel = con.name or con.device or "Network"
    if con.kind == "wifi" then
        glyph = signalGlyph(wifi and wifi.signal)
        if wifi and wifi.ssid ~= "" then
            connLabel = wifi.ssid
        end
    end

    if s.switching == true then
        glyph = "refresh"
        barWidget.setGlyphColor("secondary")
    elseif isCustomDns then
        barWidget.setGlyphColor("primary")
    else
        barWidget.setGlyphColor("on_surface")
    end

    barWidget.setGlyph(glyph)
    barWidget.setColor(isCustomDns and "primary" or "on_surface")

    if noctalia.getConfig("show_text") == true then
        barWidget.setText(connLabel)
    else
        barWidget.setText("")
    end

    local rows = {
        { key = tr("tooltip_conn"), value = connLabel .. " (" .. (con.device or "") .. ")" },
    }
    if wifi ~= nil then
        local sigText = tostring(wifi.signal or 0) .. "%"
        if wifi.band ~= "" then
            sigText = sigText .. " · " .. wifi.band
        end
        table.insert(rows, { key = tr("tooltip_signal"), value = sigText })
    end
    if con.ipv4 and #con.ipv4 > 0 then
        table.insert(rows, { key = tr("tooltip_ip"), value = con.ipv4[1] })
    end
    if con.gateway4 and con.gateway4 ~= "" then
        table.insert(rows, { key = tr("tooltip_gateway"), value = con.gateway4 })
    end
    local dnsText = dns.currentServer and dns.currentServer ~= "" and dns.currentServer or tr("none")
    if preset.label then
        dnsText = dnsText .. " (" .. preset.label .. ")"
    end
    table.insert(rows, { key = tr("tooltip_dns"), value = dnsText })
    table.insert(rows, { key = tr("tooltip_hints_k"), value = tr("tooltip_hints_v") })

    barWidget.setTooltip(rows)
end

noctalia.state.watch(STATE_KEY, function(val)
    if type(val) == "table" then
        snapshot = val
        render()
    end
end)

function onConfigChanged()
    render()
end

render()
