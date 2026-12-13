import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mammo.external import convert_cbis, convert_vindr, crop_and_scale, mask_box  # noqa: E402

CLASSES = {"mass": ["Mass"], "calcification": ["Calcification"]}


def _cfg(tmp_path):
    return {"paths": {"external": str(tmp_path / "ext")}, "inbreast": {"classes": CLASSES},
            "external": {"max_side": 400}}


def _breast(h=1000, w=600):
    img = np.full((h, w), 12, np.uint8)  # film background, not 0
    cv2.ellipse(img, (0, h // 2), (w - 100, h // 2 - 50), 0, -90, 90, 140, -1)
    return img


def test_mask_box_resizes_mask():
    m = np.zeros((50, 30), np.uint8)
    m[10:20, 5:15] = 255
    assert mask_box(m, (100, 60)) == [10.0, 20.0, 30.0, 40.0]
    assert mask_box(np.zeros((5, 5), np.uint8), (5, 5)) is None


def test_crop_and_scale_keeps_box_on_pixels():
    img = _breast()
    img[400:460, 200:260] = 255
    small, b, scale = crop_and_scale(img, np.array([[200, 400, 260, 460]], np.float32), 400)
    assert max(small.shape) == 400
    x1, y1, x2, y2 = b[0].round().astype(int)
    assert small[y1 + 2:y2 - 2, x1 + 2:x2 - 2].min() > 200


def _csv_bytes(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def test_convert_cbis_from_zip(tmp_path):
    img = _breast()
    mask = np.zeros_like(img)
    mask[400:460, 200:260] = 255
    crop = img[400:460, 200:260]
    enc = lambda a: cv2.imencode(".jpg", a)[1].tobytes()  # noqa: E731
    zp = tmp_path / "cbis.zip"
    case = {"patient_id": "P_00001", "breast_density": "3", "left or right breast": "LEFT", "image view": "CC",
            "abnormality id": "1", "abnormality type": "mass", "assessment": "4", "pathology": "MALIGNANT",
            "image file path": "Mass-Training_P_00001_LEFT_CC/st/FULL/000000.dcm",
            "cropped image file path": "x/st/ROI/000000.dcm", "ROI mask file path": "x/st/ROI/000001.dcm"}
    info = [{"image_path": "CBIS-DDSM/jpeg/FULL/1-1.jpg", "SeriesInstanceUID": "FULL", "SeriesDescription": "full mammogram images"},
            {"image_path": "CBIS-DDSM/jpeg/ROI/1-1.jpg", "SeriesInstanceUID": "ROI", "SeriesDescription": "cropped images"},
            {"image_path": "CBIS-DDSM/jpeg/ROI/1-2.jpg", "SeriesInstanceUID": "ROI", "SeriesDescription": ""}]
    empty = {k: "" for k in case}
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("jpeg/FULL/1-1.jpg", enc(img))
        z.writestr("jpeg/ROI/1-1.jpg", enc(crop))
        z.writestr("jpeg/ROI/1-2.jpg", cv2.imencode(".png", mask)[1].tobytes())
        z.writestr("csv/dicom_info.csv", _csv_bytes(info))
        z.writestr("csv/mass_case_description_train_set.csv", _csv_bytes([case]))
        for name in ("mass_case_description_test_set.csv", "calc_case_description_train_set.csv",
                     "calc_case_description_test_set.csv"):
            z.writestr("csv/" + name, _csv_bytes([empty])[: len(",".join(case)) + 1])
    meta = json.loads(Path(convert_cbis(_cfg(tmp_path), zp)).read_text())
    assert len(meta["images"]) == 1
    r = meta["images"][0]
    assert r["density"] == "C" and r["laterality"] == "L" and r["orig_split"] == "train"
    (l,) = r["lesions"]
    assert l["cls"] == 0 and l["pathology"] == "MALIGNANT"
    small = cv2.imread(str(tmp_path / "ext" / "cbis" / r["image"]), cv2.IMREAD_GRAYSCALE)
    x1, y1, x2, y2 = np.round(l["box"]).astype(int)
    assert (x2 - x1) > 5 and small[y1:y2, x1:x2].mean() > small.mean()


def test_convert_vindr(tmp_path):
    raw, csv_dir = tmp_path / "raw", tmp_path / "csv"
    (raw / "images").mkdir(parents=True)
    csv_dir.mkdir()
    img = np.zeros((500, 300), np.uint8)
    img[50:450, 0:250] = 120
    img[200:220, 100:130] = 250
    cv2.imwrite(str(raw / "images" / "a.png"), img)
    cv2.imwrite(str(raw / "images" / "n.png"), img)
    (raw / "images.csv").write_text("image_id,orig_height,orig_width,scale\na,1000,600,0.5\nn,1000,600,0.5\n")
    head = "study_id,series_id,image_id,laterality,view_position,height,width,breast_birads,breast_density,finding_categories,finding_birads,xmin,ymin,xmax,ymax,split\n"
    rows = [
        "s1,x,a,L,CC,1000,600,BI-RADS 4,DENSITY C,\"['Mass', 'Suspicious Calcification']\",BI-RADS 4,200,400,260,440,training",
        "s1,x,a,L,CC,1000,600,BI-RADS 4,DENSITY C,\"['Focal Asymmetry']\",BI-RADS 3,10,10,20,20,training",
        "s2,x,n,R,MLO,1000,600,BI-RADS 1,DENSITY B,\"['No Finding']\",,,,,,test",
    ]
    (csv_dir / "finding_annotations.csv").write_text(head + "\n".join(rows) + "\n")
    meta = json.loads(Path(convert_vindr(_cfg(tmp_path), raw, csv_dir)).read_text())
    by_id = {r["id"]: r for r in meta["images"]}
    a, n = by_id["vindr_a"], by_id["vindr_n"]
    assert sorted(l["cls"] for l in a["lesions"]) == [0, 1] and n["lesions"] == []
    assert a["density"] == "C" and n["orig_split"] == "test"
    x1, y1, x2, y2 = np.round(a["lesions"][0]["box"]).astype(int)
    small = cv2.imread(str(tmp_path / "ext" / "vindr" / a["image"]), cv2.IMREAD_GRAYSCALE)
    assert small[y1:y2, x1:x2].mean() > 200
