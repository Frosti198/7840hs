--!nonstrict
-- Multi Audio Mixer panel — native sliders for independent per-device volume (2-4+ BT/USB headphones + separate speakers).
-- Zero background polling: refreshes only when opened or clicked.

local CTL = "/home/erolox/.local/bin/multi-audio-ctl"
local MAX_SLOTS = 6
local devices = {}

local render

local function refresh()
    noctalia.runAsync({ CTL, "list" }, function(res)
        local out = if type(res) == "table" then res.stdout else res
        local list = {}
        if type(out) == "string" then
            for line in out:gmatch("[^\r\n]+") do
                local name, desc, kind, vol, muted, isDef =
                    line:match("^([^|]+)|([^|]+)|([^|]+)|(%d+)|(%d+)|(%d+)$")
                if name and #list < MAX_SLOTS then
                    table.insert(list, {
                        name = name,
                        desc = desc,
                        kind = kind,
                        vol = math.min(100, math.max(0, tonumber(vol) or 0)),
                        muted = (muted == "1"),
                        isDef = (isDef == "1"),
                    })
                end
            end
        end
        devices = list
        render()
    end, 2000)
end

local function setVol(idx, val)
    local d = devices[idx]
    if not d then return end
    local pct = math.floor((tonumber(val) or d.vol) + 0.5)
    pct = math.min(100, math.max(0, pct))
    if pct == d.vol then return end
    d.vol = pct
    render()
    noctalia.runAsync({ CTL, "vol", d.name, tostring(pct) .. "%" }, function() end, 2000)
end

local function toggleMute(idx)
    local d = devices[idx]
    if not d then return end
    noctalia.runAsync({ CTL, "mute", d.name }, function() refresh() end, 2000)
end

local function setDefault(idx)
    local d = devices[idx]
    if not d then return end
    noctalia.runAsync({ CTL, "default", d.name }, function() refresh() end, 2000)
end

-- Explicit top-level callbacks (Luau sandbox freezes _G)
function onSlide_1(v) setVol(1, v) end
function onMute_1()   toggleMute(1) end
function onDef_1()    setDefault(1) end

function onSlide_2(v) setVol(2, v) end
function onMute_2()   toggleMute(2) end
function onDef_2()    setDefault(2) end

function onSlide_3(v) setVol(3, v) end
function onMute_3()   toggleMute(3) end
function onDef_3()    setDefault(3) end

function onSlide_4(v) setVol(4, v) end
function onMute_4()   toggleMute(4) end
function onDef_4()    setDefault(4) end

function onSlide_5(v) setVol(5, v) end
function onMute_5()   toggleMute(5) end
function onDef_5()    setDefault(5) end

function onSlide_6(v) setVol(6, v) end
function onMute_6()   toggleMute(6) end
function onDef_6()    setDefault(6) end

function onRefresh()
    refresh()
end

function onOpen()
    refresh()
end

local function kindTag(kind)
    if kind == "MULTI" then return "ОБЩИЙ"
    elseif kind == "BT" then return "BT"
    elseif kind == "USB" then return "USB"
    else return "ДИНАМИКИ" end
end

function render()
    local rows = {
        ui.row({ gap = 8, justify = "space_between", align = "center" }, {
            ui.label({ text = "Микшер наушников", fontSize = 16, fontWeight = "bold", color = "primary" }),
            ui.button({ text = "Обновить", variant = "secondary", onClick = "onRefresh" }),
        }),
    }

    if #devices == 0 then
        table.insert(rows, ui.label({ text = "Загрузка устройств…", fontSize = 13, color = "on_surface_variant" }))
    end

    for i, d in ipairs(devices) do
        local volText = if d.muted then "MUTE" else (tostring(d.vol) .. "%")
        local titleColor = if d.isDef then "primary" else "on_surface"
        local defLabel = if d.isDef then "Активен" else (if d.kind == "MULTI" then "Общий" else "Соло")

        table.insert(rows, ui.column({ gap = 6, padding = 6 }, {
            ui.row({ gap = 6, justify = "space_between", align = "center" }, {
                ui.label({
                    text = "[" .. kindTag(d.kind) .. "] " .. d.desc,
                    fontSize = 13,
                    fontWeight = if d.isDef or d.kind == "MULTI" then "bold" else "normal",
                    color = titleColor,
                }),
                ui.label({
                    text = volText,
                    fontSize = 13,
                    fontWeight = "bold",
                    color = if d.muted then "error" else "primary",
                }),
            }),
            ui.row({ gap = 8, align = "center" }, {
                ui.slider({
                    value = d.vol,
                    min = 0,
                    max = 100,
                    step = 1,
                    flex = 1,
                    onChange = "onSlide_" .. i,
                }),
                ui.button({
                    text = if d.muted then "Unmute" else "Mute",
                    variant = if d.muted then "primary" else "secondary",
                    onClick = "onMute_" .. i,
                }),
                ui.button({
                    text = defLabel,
                    variant = if d.isDef then "primary" else "secondary",
                    onClick = "onDef_" .. i,
                }),
            }),
        }))
    end

    panel.render(ui.column({ gap = 8, padding = 14 }, rows))
end

render()
refresh()
