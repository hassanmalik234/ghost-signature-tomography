from __future__ import annotations

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from web_app import app


def _blank_white_data_url(width: int = 144, height: int = 96) -> str:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_web_api_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. Index HTML
        res_root = client.get("/")
        assert res_root.status_code == 200
        assert "GHOST" in res_root.text

        # 2. Health endpoint
        res_health = client.get("/api/health")
        assert res_health.status_code == 200
        health = res_health.json()
        assert health["status"] == "ok"
        assert health["backbone"] in {"resnet_se", "signet_cnn"}
        assert 0.05 <= health["threshold"] <= 1.60
        assert health["roc_auc"] > 0.5
        assert health["signers_count"] >= 5
        original_threshold = health["threshold"]

        # 3. Vault listing & samples
        res_vault = client.get("/api/vault")
        assert res_vault.status_code == 200
        signers = res_vault.json()["signers"]
        assert len(signers) >= 5
        sid = signers[0]["signer_id"]

        ref_sample = client.get(f"/api/vault/{sid}/sample/reference")
        gen_sample = client.get(f"/api/vault/{sid}/sample/genuine")
        forg_sample = client.get(f"/api/vault/{sid}/sample/forgery")
        for r in (ref_sample, gen_sample, forg_sample):
            assert r.status_code == 200
            assert r.json()["image_data_url"].startswith("data:image/png;base64,")

        ref_url = ref_sample.json()["image_data_url"]
        gen_url = gen_sample.json()["image_data_url"]
        forg_url = forg_sample.json()["image_data_url"]

        # 4. Pair verification (genuine & forgery + blank error handling)
        res_gen = client.post(
            "/api/verify",
            json={
                "reference_image": ref_url,
                "probe_image": gen_url,
                "gradcam_mode": "divergence",
            },
        )
        assert res_gen.status_code == 200
        v_gen = res_gen.json()
        assert v_gen["cam_ref_url"].startswith("data:image/png;base64,")
        assert v_gen["cam_probe_url"].startswith("data:image/png;base64,")
        assert v_gen["ink_overlay_url"].startswith("data:image/png;base64,")
        assert "ink_density_ref" in v_gen["telemetry"]
        assert 0.0 <= v_gen["confidence"] <= 100.0

        res_forg = client.post(
            "/api/verify",
            json={
                "reference_image": ref_url,
                "probe_image": forg_url,
                "gradcam_mode": "similarity",
            },
        )
        assert res_forg.status_code == 200
        v_forg = res_forg.json()
        assert 0.0 <= v_forg["distance"] <= 2.05
        assert v_gen["distance"] < v_forg["distance"]

        res_blank = client.post(
            "/api/verify",
            json={
                "reference_image": _blank_white_data_url(),
                "probe_image": gen_url,
            },
        )
        assert res_blank.status_code == 400

        # 5. 1:N Identification
        res_id = client.post("/api/vault/identify", json={"probe_image": gen_url})
        assert res_id.status_code == 200
        hits = res_id.json()["hits"]
        assert len(hits) == len(signers)
        assert hits[0]["signer_id"] == sid

        # 6. Analytics & Feature Maps
        res_ana = client.get("/api/analytics")
        assert res_ana.status_code == 200
        ana = res_ana.json()
        assert len(ana["roc_curve"]["fpr"]) > 2
        assert len(ana["layers"]) > 5
        assert len(ana["pca"]["signers"]) >= 5
        layer_name = ana["inspectable_layers"][-1]

        res_fmap = client.get(f"/api/feature-maps?signer_id={sid}&layer={layer_name}")
        assert res_fmap.status_code == 200
        fmap_data = res_fmap.json()
        assert len(fmap_data["maps"]) == 12
        assert fmap_data["maps"][0]["image_url"].startswith("data:image/png;base64,")

        # 7. Threshold clamping & update (restored afterwards)
        try:
            res_t = client.post("/api/threshold", json={"threshold": 5.0})
            assert res_t.status_code == 200
            assert res_t.json()["threshold"] == 1.6
        finally:
            client.post("/api/threshold", json={"threshold": original_threshold})

        # 8. Vault Enroll + Delete round-trip (cleaned up in finally)
        created_id = None
        try:
            res_enroll = client.post(
                "/api/vault/enroll",
                json={
                    "display_name": "Web Test Signer",
                    "note": "Automated test",
                    "samples": [ref_url, gen_url],
                },
            )
            assert res_enroll.status_code == 200
            created_id = res_enroll.json()["signer"]["signer_id"]
            assert created_id.startswith("web_test_signer")
        finally:
            if created_id:
                res_del = client.delete(f"/api/vault/{created_id}")
                assert res_del.status_code == 200


if __name__ == "__main__":
    test_web_api_end_to_end()
    print("ALL WEB API TESTS PASSED")
