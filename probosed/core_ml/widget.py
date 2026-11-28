"""
probosed.core_ml.widget
=======================
Interactive labeling of core image patches with the two-axis scheme used
throughout ProboSed: Fabric Preservation Index (FPI, 0-3) and process flag
(T/G/D/F/U).

VCDLabeler shows each image in a folder in turn and appends one row per
labeled patch to a CSV. labels_to_fpi() reads that CSV back and adds the
failure threshold theta = clip(2 FPI / 3, 0, 2) used by the slope model.

ipywidgets, IPython and Pillow are imported only when the widget is
started, so the CSV helpers work without them: pip install probosed[widgets]
"""

import os
from datetime import datetime, timezone

import pandas as pd


class VCDLabeler:
    """
    Interactive two-axis FPI + Process Flag labeler for core image patches.

    Parameters
    ----------
    patch_folder : str
        Directory containing image patches (.jpg, .jpeg, .png, .tif, .tiff).
    output_csv : str
        Path to the progressive output CSV. Created if absent; appended if present.
    authors : list of str
        Observer names displayed in the observer dropdown.
    default_expedition : str
        Pre-selected expedition code ('405', '308', '386').
    """

    # ── Two-axis schema ───────────────────────────────────────────────────────
    FPI_OPTIONS = [
        '0 — Fully remobilized / chaotic (MTD interior)',
        '1 — Scaly / shear fabric (fault zone or basal shear)',
        '2 — Coherent block (partially disrupted)',
        '3 — Intact primary fabric (undisturbed hemipelagic)',
    ]
    FPI_VALUES = {opt: int(opt[0]) for opt in FPI_OPTIONS}

    PROCESS_FLAG_OPTIONS = [
        'T — Tectonic (fault fabric, scaly clay, tectonic mélange)',
        'G — Gravitational (MTD, slump, debris flow)',
        'D — Depositional (laminated, graded, bioturbated primary fabric)',
        'F — Fluid escape (pipe, chimney, dewatering structure)',
        'U — Undetermined (fabric present, origin ambiguous)',
    ]
    PROCESS_FLAG_VALUES = {opt: opt[0] for opt in PROCESS_FLAG_OPTIONS}

    LITHOLOGY_OPTIONS = [
        'Hemipelagic mud',
        'Turbidite (sand)',
        'Turbidite (mud)',
        'Volcanic ash',
        'Carbonate ooze',
        'Mixed / uncertain',
    ]

    EXPEDITION_OPTIONS = ['405', '308', '386']

    OUTPUT_COLUMNS = [
        'filename', 'expedition', 'observer', 'lithology',
        'fpi', 'process_flag', 'confidence', 'notes', 'timestamp',
    ]

    def __init__(self, patch_folder, output_csv, authors, default_expedition='405'):
        # Session settings
        self.patch_folder = patch_folder
        self.output_csv = output_csv
        self.authors = authors
        self.default_expedition = default_expedition

        # Image files to label, in name order (names usually encode depth)
        self.patch_files = sorted([
            f for f in os.listdir(patch_folder)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
        ])
        self.index = 0   # position of the image currently shown

        # Create the output CSV with its header if it does not exist yet;
        # an existing file is appended to, so a session can be resumed
        if not os.path.exists(output_csv):
            pd.DataFrame(columns=self.OUTPUT_COLUMNS).to_csv(output_csv, index=False)

    # ── θ mapping (same as probosed.slope.stability.threshold_from_fpi) ─────
    @staticmethod
    def threshold_from_fpi(fpi):
        """Map FPI integer to normalized stability threshold θ ∈ [0, 2]."""
        # theta = 2 * FPI / 3, clipped to [0, 2]
        return float(min(max(int(fpi) * (2.0 / 3.0), 0.0), 2.0))

    # ── Label CSV → FPI and θ ─────────────────────────────────────────────────
    @staticmethod
    def labels_to_fpi(csv_path):
        """
        Load a completed labels CSV and return a DataFrame with
        fpi (int, 0–3) and process_flag (str, T/G/D/F/U) columns.
        The theta column is computed via threshold_from_fpi().

        Parameters
        ----------
        csv_path : str
            Path to the output CSV produced by this labeler.

        Returns
        -------
        pd.DataFrame
            One row per labeled patch with fpi, process_flag, and theta columns.
        """
        # Read the labels and normalize column names
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]

        # The two-axis labeler always writes an fpi column
        if 'fpi' not in df.columns:
            raise KeyError(
                f"'fpi' column not found in {csv_path}. "
                "Ensure the CSV was produced by the two-axis VCDLabeler."
            )
        # FPI as a nullable integer, then the matching failure threshold
        df['fpi'] = pd.to_numeric(df['fpi'], errors='coerce').astype('Int64')
        df['theta'] = df['fpi'].apply(
            lambda x: VCDLabeler.threshold_from_fpi(x) if pd.notna(x) else float('nan')
        )
        return df

    # ── Widget builder ────────────────────────────────────────────────────────
    def _build_widgets(self):
        """Create the input controls; returns them in a dict keyed by name."""
        import ipywidgets as widgets

        # Who is labeling, and which expedition the patches come from
        observer_dd = widgets.Dropdown(
            options=self.authors, description='Observer:', layout=widgets.Layout(width='280px')
        )
        expedition_dd = widgets.Dropdown(
            options=self.EXPEDITION_OPTIONS,
            value=self.default_expedition,
            description='Expedition:',
            layout=widgets.Layout(width='200px'),
        )
        # The observation itself: lithology, FPI and process flag
        lithology_dd = widgets.Dropdown(
            options=self.LITHOLOGY_OPTIONS, description='Lithology:', layout=widgets.Layout(width='320px')
        )
        fpi_dd = widgets.Dropdown(
            options=self.FPI_OPTIONS,
            description='FPI:',
            layout=widgets.Layout(width='480px'),
            style={'description_width': '40px'},
        )
        flag_dd = widgets.Dropdown(
            options=self.PROCESS_FLAG_OPTIONS,
            description='Flag:',
            layout=widgets.Layout(width='480px'),
            style={'description_width': '40px'},
        )
        # Confidence (1-5) and free-text notes
        confidence_slider = widgets.IntSlider(
            value=3, min=1, max=5, step=1,
            description='Confidence:', layout=widgets.Layout(width='340px')
        )
        notes_box = widgets.Textarea(
            placeholder='Optional notes…',
            description='Notes:',
            layout=widgets.Layout(width='480px', height='60px'),
        )
        # Buttons, status line and the image area
        save_btn = widgets.Button(description='Save & Next', button_style='success')
        skip_btn = widgets.Button(description='Skip', button_style='warning')
        status_label = widgets.Label('')
        image_out = widgets.Output()

        return dict(
            observer=observer_dd, expedition=expedition_dd, lithology=lithology_dd,
            fpi=fpi_dd, flag=flag_dd, confidence=confidence_slider,
            notes=notes_box, save_btn=save_btn, skip_btn=skip_btn,
            status=status_label, image_out=image_out,
        )

    def _show_image(self, w):
        """Display the current image and update the progress line."""
        from IPython.display import display, clear_output
        from PIL import Image
        with w['image_out']:
            # Replace the previous image
            clear_output(wait=True)

            # Stop when every image has been shown
            if self.index >= len(self.patch_files):
                print('All patches labeled.')
                return

            # Load the image and shrink it to fit the notebook
            fname = self.patch_files[self.index]
            path  = os.path.join(self.patch_folder, fname)
            img   = Image.open(path)
            img.thumbnail((900, 600))
            display(img)

            # Progress, e.g. "Image 12 / 340: patch_0011.png"
            w['status'].value = (
                f'Image {self.index + 1} / {len(self.patch_files)}: {fname}'
            )

    def _save_label(self, w):
        """Append the current selections as one row of the output CSV."""
        fname = self.patch_files[self.index]

        # Dropdown text -> stored codes (e.g. "1 — Scaly ..." -> 1, "G — ..." -> "G")
        fpi_val  = self.FPI_VALUES[w['fpi'].value]
        flag_val = self.PROCESS_FLAG_VALUES[w['flag'].value]

        # One row per labeled image, timestamped in UTC
        row = {
            'filename':     fname,
            'expedition':   w['expedition'].value,
            'observer':     w['observer'].value,
            'lithology':    w['lithology'].value,
            'fpi':          fpi_val,
            'process_flag': flag_val,
            'confidence':   w['confidence'].value,
            'notes':        w['notes'].value.strip(),
            'timestamp':    datetime.now(timezone.utc).isoformat(),
        }

        # Append in the header's column order
        pd.DataFrame([row], columns=self.OUTPUT_COLUMNS).to_csv(
            self.output_csv, mode='a', header=False, index=False
        )

    def start(self):
        """Launch the labeling widget."""
        from IPython.display import display
        import ipywidgets as widgets

        # Nothing to label
        if not self.patch_files:
            print(f'No image files found in: {self.patch_folder}')
            return

        w = self._build_widgets()

        # Save: write the row, clear the notes, move to the next image
        def on_save(_):
            if self.index >= len(self.patch_files):
                return
            self._save_label(w)
            w['notes'].value = ''
            self.index += 1
            self._show_image(w)

        # Skip: move on without writing a row
        def on_skip(_):
            w['notes'].value = ''
            self.index += 1
            self._show_image(w)

        # Wire the buttons, show the first image, then lay out the controls
        w['save_btn'].on_click(on_save)
        w['skip_btn'].on_click(on_skip)

        self._show_image(w)

        display(widgets.VBox([
            w['image_out'],
            w['status'],
            widgets.HBox([w['observer'], w['expedition']]),
            w['lithology'],
            w['fpi'],
            w['flag'],
            w['confidence'],
            w['notes'],
            widgets.HBox([w['save_btn'], w['skip_btn']]),
        ]))