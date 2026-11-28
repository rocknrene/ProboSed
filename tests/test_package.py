"""Package-level checks: version, imports without optional extras."""
import importlib
import probosed


def test_version():
    assert probosed.__version__ == "2.0.0"


def test_core_modules_import_without_extras():
    for m in ("probosed.slope.stability", "probosed.core_ml.labeler",
              "probosed.slope.toy_model", "probosed.transport.agents"):
        importlib.import_module(m)


def test_two_axis_widget_reads_labels_without_ipywidgets(tmp_path):
    from probosed.core_ml.widget import VCDLabeler
    p = tmp_path / "labels.csv"
    p.write_text("filename,expedition,fpi,process_flag\na.png,405,1,G\nb.png,405,3,D\n")
    df = VCDLabeler.labels_to_fpi(p)
    assert list(df["theta"].round(3)) == [0.667, 2.0]
