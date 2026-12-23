"""Names, colors and settings used by both plot scripts."""
import matplotlib.pyplot as plt
import seaborn as sns

# Method IDs, the same as in the extraction_methods table in the database
METHOD_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]

# Extractor names in the database, and their method ID
DB_NAME_TO_ID = {
    'chandra': 1,
    'marker': 2,
    'xml_extraction': 3,
    'docling': 4,
    'pix2text': 5,
    'mineru_text': 6,
    'mineru_image': 7,
    'paddleocr_text': 8,
    'paddleocr_image': 9,
    'llamaparse_text': 10,
    'reducto_text': 11,
    'glm_ocr': 12,
    'nougat_text': 13,
    'glmocr_hf': 15,
}

METHOD_LABELS = {
    1: 'Chandra',
    2: 'Marker',
    3: 'XML Extraction',
    4: 'Docling',
    5: 'Pix2Text',
    6: 'MinerU Text',
    7: 'MinerU Image',
    8: 'PaddleOCR Text',
    9: 'PaddleOCR Image',
    10: 'LlamaParse Text',
    11: 'Reducto Text',
    12: 'GLM-OCR (API)',
    13: 'Nougat',
    15: 'GLM-OCR',
}

METHOD_COLORS = {
    1: '#378ADD', 2: '#1D9E75', 3: '#BA7517', 4: '#D4537E', 5: '#534AB7',
    6: '#E34948', 7: '#EB6834', 8: '#8E44AD', 9: '#16A085', 10: '#2C3E50',
    11: '#F39C12', 12: '#C0392B', 13: '#7F8C8D', 15: '#27AE60',
}

METHOD_MARKERS = {
    1: 'o', 2: '^', 3: 's', 4: 'X', 5: 'D', 6: 'P', 7: '*',
    8: 'v', 9: 'h', 10: 'p', 11: '<', 12: '>', 13: 'd', 15: 'H',
}

# Font sizes
TITLE_FS = 14
LABEL_FS = 13
TICK_FS = 11
LEGEND_FS = 10


def map_extractor_names(names):
    """Turn extractor names into method IDs.

    Returns the IDs and a list of names that are not in DB_NAME_TO_ID.
    """
    ids = names.map(DB_NAME_TO_ID)
    unknown = sorted(set(names[ids.isna()]))
    return ids, unknown


def finish_axes(ax, title=None, xlabel=None, ylabel=None, grid='y'):
    """Add the title, axis labels and grid, and remove the top and right borders."""
    if title:
        ax.set_title(title, fontsize=TITLE_FS)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FS)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    if grid in ('y', 'both'):
        ax.yaxis.grid(True, linewidth=0.5, alpha=0.5)
    if grid in ('x', 'both'):
        ax.xaxis.grid(True, linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    sns.despine(ax=ax)


def save_figure(fig, path, dpi=200):
    """Save the figure to path and close it."""
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {path}")
