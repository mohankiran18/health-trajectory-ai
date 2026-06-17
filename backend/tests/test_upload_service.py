import io

import pytest
from starlette.datastructures import UploadFile

from backend.app.services.upload import parse_upload_file


def make_upload(content: str, filename: str):
    return UploadFile(io.BytesIO(content.encode("utf-8")), filename=filename)


def test_parse_upload_file_returns_preview():
    csv = "user_id,date,TotalSteps,Calories,VeryActiveMinutes,SedentaryMinutes,TotalMinutesAsleep,hr_mean,hr_std\n"
    csv += "user_1,2024-01-01,1000,200,30,1200,400,70,5\n"
    upload = make_upload(csv, "sample.csv")

    result = parse_upload_file(upload)

    assert result["filename"] == "sample.csv"
    assert result["rows_processed"] == 1
    assert "columns" in result
    assert result["preview"][0]["user_id"] == "user_1"
    assert result["capabilities"]["clustering"] is True


def test_parse_upload_file_rejects_non_csv():
    upload = make_upload("a,b,c\n1,2,3\n", "sample.txt")
    with pytest.raises(Exception):
        parse_upload_file(upload)
