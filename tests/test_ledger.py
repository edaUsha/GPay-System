
import pandas as pd
import pytest
import ledger

#- pytest.fixture prepares test data.
#- tmp_path creates a temporary directory.
#- monkeypatch temporarily changes the database path.
#- assert checks whether the actual result matches the expected result.
@pytest.fixture
def test_users(tmp_path, monkeypatch):
    """Create an isolated user database for testing."""

    users_file = tmp_path / "users.csv"

    users = pd.DataFrame([
        {"user_id": "USER_A", "balance": 5000.0, "currency": "INR"},
        {"user_id": "USER_B", "balance": 1500.0, "currency": "INR"}
    ])

    users.to_csv(users_file, index=False)

    monkeypatch.setattr(
        ledger, "USER_DB_PATH", str(users_file)
    )

    return users_file


def test_valid_transfer(test_users):
    status, message = ledger.run_rule_based_checks(
        "USER_A", "USER_B", 500
    )

    assert status == "PASS"
    assert message == "SUCCESS"


def test_invalid_recipient(test_users):
    status, message = ledger.run_rule_based_checks(
        "USER_A", "USER_X", 500
    )

    assert status == "REJECT"
    assert message == "INVALID RECIPIENT"


def test_insufficient_balance(test_users):
    status, message = ledger.run_rule_based_checks(
        "USER_A", "USER_B", 10000
    )

    assert status == "REJECT"
    assert message == "NOT ENOUGH BALANCE"


def test_self_transfer(test_users):
    status, message = ledger.run_rule_based_checks(
        "USER_A", "USER_A", 500
    )

    assert status == "REJECT"
    assert message == "INVALID TRANSACTION"
