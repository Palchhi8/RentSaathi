"""Channel adapter layer for messaging channels (Telegram, WhatsApp, etc.)."""
from app.channels.base import ChannelAdapter, InMemoryChannelAdapter

__all__ = ["ChannelAdapter", "InMemoryChannelAdapter"]
