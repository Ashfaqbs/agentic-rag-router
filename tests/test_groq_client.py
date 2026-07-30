from unittest.mock import MagicMock, patch

from app.groq_client import chat_completion


@patch("app.groq_client._get_client")
def test_chat_completion_returns_message_content(mock_get_client):
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "hello there"
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    mock_get_client.return_value = mock_client

    result = chat_completion(system_prompt="be helpful", user_prompt="hi")

    assert result == "hello there"
    mock_client.chat.completions.create.assert_called_once()
