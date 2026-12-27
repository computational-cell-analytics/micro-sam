"""The look of the demo. The colors and the rounded shapes are from the micro-sam2 logo."""

import gradio as gr

from segmentation import CLASS_COLORS, PROMPT_COLORS


PURPLE, GREEN, CREAM = "#5b4c99", "#4b9e80", "#fbf3e9"

PURPLES = gr.themes.Color(
    c50="#f4f2fa", c100="#e8e4f4", c200="#d2cbea", c300="#b3a8d9", c400="#8f81c2", c500="#7263ae", c600=PURPLE,
    c700="#4a3d80", c800="#393063", c900="#292348", c950="#1a162f"
)

THEME = gr.themes.Base(
    primary_hue=PURPLES, secondary_hue=PURPLES, neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Nunito"), "ui-rounded", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg, spacing_size=gr.themes.sizes.spacing_md,
).set(
    body_background_fill="#fdfaf5", body_background_fill_dark="#15131c",
    body_text_color="#2b2640", body_text_color_dark="#ece8f5",
    body_text_color_subdued="#7d7691", body_text_color_subdued_dark="#9f98b5",
    block_background_fill="transparent", block_background_fill_dark="transparent",
    block_border_width="0px", block_border_width_dark="0px", block_shadow="none", block_padding="0px",
    block_title_text_weight="700", block_title_text_size="0.85rem",
    block_title_text_color="*body_text_color_subdued", block_title_text_color_dark="*body_text_color_subdued",
    panel_background_fill="transparent", panel_background_fill_dark="transparent",
    border_color_primary="#e9e2d8", border_color_primary_dark="#322d44",
    checkbox_label_background_fill="white", checkbox_label_background_fill_dark="#1f1c2a",
    checkbox_label_background_fill_hover="#f4f2fa", checkbox_label_background_fill_hover_dark="#292539",
    checkbox_label_background_fill_selected=PURPLE, checkbox_label_background_fill_selected_dark=PURPLE,
    checkbox_label_text_color_selected="white", checkbox_label_text_color_selected_dark="white",
    checkbox_label_border_color="#e9e2d8", checkbox_label_border_color_dark="#322d44",
    checkbox_label_border_color_selected=PURPLE, checkbox_label_border_color_selected_dark=PURPLE,
    checkbox_label_border_width="1px", checkbox_label_border_width_dark="1px", checkbox_label_shadow="none",
    checkbox_label_text_weight="600",
    input_background_fill="white", input_background_fill_dark="#1f1c2a",
    input_border_width="1px", input_border_width_dark="1px",
    input_border_color="#e9e2d8", input_border_color_dark="#322d44",
    button_primary_background_fill=GREEN, button_primary_background_fill_dark=GREEN,
    button_primary_background_fill_hover="#3f8a6f", button_primary_background_fill_hover_dark="#57b092",
    button_primary_text_color="white", button_primary_border_color=GREEN, button_primary_border_color_dark=GREEN,
    button_secondary_background_fill="transparent", button_secondary_background_fill_dark="transparent",
    button_secondary_background_fill_hover="#f4f2fa", button_secondary_background_fill_hover_dark="#292539",
    button_secondary_border_color="#d2cbea", button_secondary_border_color_dark="#4a4364",
    button_secondary_text_color="*body_text_color", button_secondary_text_color_dark="*body_text_color",
    slider_color=PURPLE, slider_color_dark="#8f81c2",
)


def get_dots(selector, colors):
    """Show a dot with the color of each choice in the radio buttons."""
    return "\n".join(
        f"{selector} label:nth-of-type({i})::before {{background: rgb{tuple(color)};}}"
        for i, color in enumerate(colors, 1)
    )


CSS = """
footer {display: none !important;}
.gradio-container {width: 100% !important; max-width: 1240px !important; margin: 0 auto !important;}
.gradio-container {padding-top: 28px !important;}
.form {background: transparent !important; border: none !important; overflow: visible !important; gap: 18px !important;}

#header {align-items: center;}
#header h1 {font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 4px;}
#header p {margin: 0; font-size: 1.02rem; color: var(--body-text-color-subdued); line-height: 1.8;}
#header a {color: var(--body-text-color); font-weight: 700; text-decoration: none; margin-right: 18px;}
#header a:hover {color: #4b9e80;}
#logo img {width: 210px; margin-left: auto;}

#tools input, #subtools input, #examples input, #prompts input, #classes input {display: none;}
#tools label, #subtools label, #examples label, #prompts label, #classes label {
    cursor: pointer; transition: background .15s, border-color .15s, transform .15s;
}
#tools label span, #subtools label span, #examples label span, #prompts label span, #classes label span {margin: 0;}

#tools {margin-top: 12px; overflow: visible !important;}
#tools .wrap {display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px;}
#tools label {
    flex-direction: column; align-items: flex-start; gap: 4px; padding: 20px 24px; border-radius: 18px;
    font-size: 1.2rem; font-weight: 800;
}
#tools label:hover {transform: translateY(-2px); border-color: #8f81c2;}
#tools label::after {font-size: 0.92rem; font-weight: 500; opacity: 0.75;}
#tools label:nth-of-type(1)::after {content: "Find Cells, Nuclei and Mitochondria in 2D and 3D";}
#tools label:nth-of-type(2)::after {content: "Follow Cells and Their Divisions Over Time";}
#tools label:nth-of-type(3)::after {content: "Sort Pixels or Objects Into Classes";}

#subtools .wrap {justify-content: center; gap: 10px;}
#subtools label {border-radius: 999px; padding: 9px 26px; font-size: 1rem;}

#hint {text-align: center; color: var(--body-text-color-subdued); margin: 2px 0 10px;}
#hint em {font-style: normal; font-weight: 700; color: var(--body-text-color);}
#status {padding: 10px 14px; border-radius: 12px; border: 1px solid #4b9e80;}
#status p {font-size: 0.88rem; margin: 0;}
#caption {margin-top: -10px;}
#caption p {font-size: 0.82rem; color: var(--body-text-color-subdued); margin: 0;}

#examples label {border-radius: 999px; padding: 7px 14px; font-size: 0.88rem;}
#prompts .wrap {display: grid; grid-template-columns: 1fr 1fr; gap: 8px;}
#prompts label:last-of-type {grid-column: span 2;}
#classes .wrap {display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;}
#prompts label, #classes label {padding: 9px 12px; gap: 8px; font-size: 0.88rem;}
#prompts label::before, #classes label::before {
    content: ""; width: 9px; height: 9px; border-radius: 50%; flex: none; box-shadow: 0 0 0 2px rgb(255 255 255 / 0.85);
}

/* The error message is in the corner of the page. The label of Gradio blocks the image and the slider. */
[data-testid="status-tracker"]:has(.error) {display: none !important;}

/* Gradio shows hidden elements again after an update of their column, so CSS hides them. */
.internal {display: none !important;}

#sidebar {gap: 18px;}
#sidebar button {border-radius: 12px; font-weight: 700;}

#image {border-radius: 18px; overflow: hidden; background: #0d0c12;}
#image img {width: 100%; height: 100%; object-fit: contain; cursor: crosshair; touch-action: none;}
"""

CSS += get_dots("#prompts", [*[PROMPT_COLORS[1], PROMPT_COLORS[0]] * 2, PROMPT_COLORS[1]]) + "\n"
CSS += get_dots("#classes", CLASS_COLORS)
