"""
scripts/aplicar_notas_v3.py
Injeta exclusivamente as Notas do Apresentador (guia de estudo, conceitos e defesa)
nos 17 slides de Apresentacao_Final_Modelos_de_Linguagem_e_Generativos_Candido_Moreira_v3.pptx,
sem modificar nenhuma forma, imagem, fonte, tabela ou layout dos slides.
"""

from pathlib import Path
from pptx import Presentation

from notas_estudo_parte1_v3 import SLIDE_NOTES_V3

ROOT_DIR = Path(__file__).resolve().parent.parent
V3_PPTX_PATH = (
    ROOT_DIR
    / "apresentacao"
    / "apoio apresentação dos slides"
    / "Apresentacao_Final_Modelos_de_Linguagem_e_Generativos_Candido_Moreira_v3.pptx"
)


def apply_notes():
    prs = Presentation(str(V3_PPTX_PATH))
    n_slides = len(prs.slides)
    if n_slides != len(SLIDE_NOTES_V3):
        raise ValueError(
            f"Esperado {len(SLIDE_NOTES_V3)} slides em v3, mas encontrado {n_slides}."
        )

    for idx, slide in enumerate(prs.slides, start=1):
        notes_slide = slide.notes_slide
        notes_slide.notes_text_frame.text = SLIDE_NOTES_V3[idx].strip()

    prs.save(str(V3_PPTX_PATH))
    print(f"Notas aplicadas com sucesso nos {n_slides} slides de: {V3_PPTX_PATH}")


if __name__ == "__main__":
    apply_notes()
