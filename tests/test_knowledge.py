"""Reference marker layer: GMT loading, label matching, normal-type matching."""
from scomicsagent.knowledge import load_gmt, match_label


def test_load_gmt_and_match(tmp_path):
    g = tmp_path / "m.gmt"
    g.write_text("panglao_B_cells\t/\tMS4A1\tCD79A\npanglao_NK_cells\t/\tNKG7\tGNLY\n"
                 "panglao_Monocytes\t/\tCD14\tLYZ\npanglao_Endothelial_cells\t/\tPECAM1\tVWF\n"
                 "panglao_Endothelial_cells_(aorta)\t/\tX\tY\npanglao_Ciliated_cells\t/\tFOXJ1\tDNAH5\n")
    ref = load_gmt(g)
    assert ref["B cells"] == ["MS4A1", "CD79A"]
    types = list(ref)
    assert match_label("B cell", types) == "B cells"
    assert match_label("natural killer cell", types) == "NK cells"
    assert match_label("CD14-positive monocyte", types) == "Monocytes"
    assert match_label("non-classical monocyte", types) == "Monocytes"
    assert match_label("endothelial cell of hepatic sinusoid", types) == "Endothelial cells"
    assert match_label("Unresolved (B cell?)", types) is None
    assert match_label("cycling myeloid cell", types) is None
