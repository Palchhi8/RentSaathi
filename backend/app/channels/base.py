"""Base Channel Adapter protocol and in-memory mock adapter.

Per PROJECT_SPEC.md channel rule:
"All chat logic lives in services, never in a channel library.
Channels implement one interface: send_text, send_photo, send_buttons, download_photo.
Bookings and messages store channel and chat id."
"""
from typing import Any, Dict, List, Optional, Protocol, Tuple, Union
import os


class ChannelAdapter(Protocol):
    """Protocol defining the single interface all messaging channels must implement."""

    async def send_text(self, chat_id: str, text: str) -> bool:
        """Send a plain text message to the specified chat_id."""
        ...

    async def send_photo(
        self,
        chat_id: str,
        photo: Union[str, bytes],
        caption: Optional[str] = None,
    ) -> bool:
        """Send a photo (from file path or raw bytes) with optional caption."""
        ...

    async def send_buttons(
        self,
        chat_id: str,
        text: str,
        buttons: List[Tuple[str, str]],
    ) -> bool:
        """
        Send a message with interactive buttons.
        Each button is a tuple of (label, callback_data_or_url).
        """
        ...

    async def download_photo(self, photo_id: Any, dest_path: str) -> str:
        """
        Download a photo from the channel given its handle/id into dest_path.
        Returns the absolute destination path.
        """
        ...


class InMemoryChannelAdapter:
    """In-memory channel adapter used for testing and headless simulations."""

    def __init__(self) -> None:
        self.sent_texts: List[Dict[str, str]] = []
        self.sent_photos: List[Dict[str, Any]] = []
        self.sent_buttons: List[Dict[str, Any]] = []
        self.sent_contact_requests: List[Dict[str, str]] = []

    async def send_text(self, chat_id: str, text: str) -> bool:
        self.sent_texts.append({"chat_id": str(chat_id), "text": str(text)})
        return True

    async def send_contact_request(
        self,
        chat_id: str,
        text: str,
        button_label: str = "Share Phone Number",
    ) -> bool:
        self.sent_contact_requests.append({
            "chat_id": str(chat_id),
            "text": str(text),
            "button_label": button_label,
        })
        self.sent_texts.append({"chat_id": str(chat_id), "text": str(text)})
        return True

    async def send_photo(
        self,
        chat_id: str,
        photo: Union[str, bytes],
        caption: Optional[str] = None,
    ) -> bool:
        self.sent_photos.append({
            "chat_id": str(chat_id),
            "photo": photo,
            "caption": caption,
        })
        return True

    async def send_buttons(
        self,
        chat_id: str,
        text: str,
        buttons: List[Tuple[str, str]],
    ) -> bool:
        self.sent_buttons.append({
            "chat_id": str(chat_id),
            "text": str(text),
            "buttons": list(buttons),
        })
        return True

    async def download_photo(self, photo_id: Any, dest_path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        if isinstance(photo_id, bytes):
            with open(dest_path, "wb") as f:
                f.write(photo_id)
        elif isinstance(photo_id, str) and os.path.exists(photo_id):
            with open(photo_id, "rb") as src, open(dest_path, "wb") as dst:
                dst.write(src.read())
        else:
            with open(dest_path, "wb") as f:
                f.write(b"mock_photo_data")
        return os.path.abspath(dest_path)
