"""Run against the started demo. The two valid checks increment its aggregate counter."""
import os
import requests
from settings import EXAMPLE

URL = os.environ.get("MEDASSIST_API", "http://127.0.0.1:8765")


def check():
    assert requests.get(URL+"/health", timeout=5).json()["status"] == "ok"
    previous = requests.get(URL+"/stats", timeout=5).json()["requests"]
    case = {"temperature": EXAMPLE[0], "symptoms": EXAMPLE[1:]}
    for _ in range(2):
        response = requests.post(URL+"/predict", json=case, timeout=10)
        response.raise_for_status()
        rows = response.json()["results"]
        assert len(rows) == 2 and rows[0]["score"] >= rows[1]["score"]
        for row in rows:
            assert len(row["contributions"]) == 6 and 0 <= row["score"] <= 1
            assert abs(row["base"] + sum(row["contributions"].values()) - row["score"]) < 1e-9
        if _ == 0:
            first = rows
        else:
            assert rows == first
    for invalid in [{}, {**case, "temperature": 47}, {**case, "symptoms": [False]},
                    {**case, "symptoms": [1]*5}, {**case, "extra": 0}]:
        assert requests.post(URL+"/predict", json=invalid, timeout=5).status_code == 422
    assert requests.get(URL+"/stats", timeout=5).json()["requests"] == previous + 2
    assert "medassist_predictions_total" in requests.get(URL+"/metrics", timeout=5).text
    print("OK: health, ranking, both SHAP sums, repeatability, 5 invalid inputs, counters and metrics.")


if __name__ == "__main__":
    check()
