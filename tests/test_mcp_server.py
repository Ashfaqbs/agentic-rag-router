import pytest

from app.mcp_server import calculate, get_current_datetime, lookup_candidate_status


def test_get_current_datetime_returns_iso_format():
    result = get_current_datetime()
    assert "T" in result


def test_calculate_evaluates_simple_expression():
    assert calculate("2 + 2") == "4"


def test_calculate_rejects_unsafe_expression():
    result = calculate("__import__('os').system('echo hi')")
    assert "error" in result.lower()


def test_lookup_candidate_status_known_name():
    result = lookup_candidate_status("Jane Doe")
    assert "background verification" in result.lower()


def test_lookup_candidate_status_unknown_name():
    result = lookup_candidate_status("Nobody Here")
    assert "not found" in result.lower()
