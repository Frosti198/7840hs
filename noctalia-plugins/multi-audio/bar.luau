--!nonstrict
-- Multi Audio Mixer — zero-idle bar button (opens per-device volume sub-mixer panel).

local function render()
    barWidget.setTooltip("Микшер наушников (BT + USB)")
    barWidget.render(ui.row({ align = "center" }, {
        ui.glyph({ name = "headphones" }),
    }))
end

function update()
    render()
end

function onClick()
    noctalia.togglePanel("erolox/multi-audio:panel")
end

render()
