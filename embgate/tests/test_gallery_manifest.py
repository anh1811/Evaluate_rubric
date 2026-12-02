import importlib.util
from pathlib import Path

from PIL import Image

from embgate.dataio import slugify

ROOT = Path(__file__).resolve().parents[1]


def test_slugify_vietnamese_keywords():
    assert slugify("Áo dài nam") == "ao_dai_nam"
    assert slugify("Áo Nhật Bình") == "ao_nhat_binh"
    assert slugify("Khăn mỏ quạ") == "khan_mo_qua"
    assert slugify("Guốc mộc") == "guoc_moc"
    assert slugify("Yếm") == "yem"
    assert slugify("Đèn lồng") == "den_long"
    assert slugify("ao_dai") == "ao_dai"
    assert slugify("ao-dai nam ") == "ao_dai_nam"


def test_scan_uses_first_level_folder_as_keyword(tmp_path):
    spec = importlib.util.spec_from_file_location("mgm", ROOT / "scripts/make_gallery_manifest.py")
    mgm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mgm)
    for rel in ["Áo dài/1.jpg", "Áo dài/sub/2.png", "non_la/a.jpg", "loose.jpg", "non_la/x.txt"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".txt":
            p.write_text("x")
        else:
            Image.new("RGB", (4, 4)).save(p)
    rows, loose = mgm.scan(tmp_path)
    assert sorted((kw, sid) for _, kw, sid in rows) == [
        ("non_la", "non_la"), ("Áo dài", "ao_dai"), ("Áo dài", "ao_dai")]
    assert len(loose) == 1
