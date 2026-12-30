import hashlib
import json

from backend.app.scope import THRESHOLD, should_refuse
from backend.scripts.calibrate_scope import DEV, GRID, OUTPUT, measure


def test_task_gate():
    task = "Giúp tôi tạo slide trình bày về tuyển dụng nhân viên."
    assert should_refuse(task, THRESHOLD - 0.01)
    assert not should_refuse(task, THRESHOLD)
    assert not should_refuse("Ai được hưởng tiền trợ cấp?", 0.81)


def test_preserve_legal_intent():
    assert not should_refuse(
        "Theo luật, việc kinh doanh phần mềm cần điều kiện nào?", 0.83
    )


def test_development_report():
    report = json.loads(OUTPUT.read_bytes())
    assert report["sha256"] == hashlib.sha256(DEV.read_bytes()).hexdigest()
    assert report["selected"]["threshold"] == THRESHOLD
    assert [measure(report["rows"], threshold) for threshold in GRID] == report["grid"]
    assert report["selected"]["false_refusals"] <= report["baseline"]["false_refusals"]
    assert (
        report["selected"]["correct_refusals"] > report["baseline"]["correct_refusals"]
    )
