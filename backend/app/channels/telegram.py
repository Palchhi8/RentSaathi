"""Telegram Channel Adapter using python-telegram-bot (v20+ async).

Per PROJECT_SPEC.md:
"Channels: Telegram (python-telegram-bot, polling) behind a channel adapter interface so WhatsApp can be added."
"The Telegram code only translates between Telegram and handle_incoming."
"""
import asyncio
import contextlib
import io
import logging
import os
from typing import Any, List, Optional, Tuple, Union

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
    Update,
)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from app.channels.base import ChannelAdapter
from app.config import settings

logger = logging.getLogger(__name__)


class TelegramAdapter(ChannelAdapter):
    """
    Channel adapter communicating with the Telegram Bot API.
    Acts as a pure translation bridge between Telegram events and handle_incoming().
    """

    def __init__(self, token: Optional[str] = None) -> None:
        self.token = token or settings.telegram_bot_token
        self._app: Optional[Application] = None

    @property
    def bot(self):
        if not self._app:
            self._app = self.build_application()
        return self._app.bot

    def build_application(self) -> Application:
        """Build and configure the python-telegram-bot Application instance."""
        if not self.token:
            raise ValueError(
                "Telegram bot token is not configured. Set TELEGRAM_BOT_TOKEN in .env or settings."
            )

        app = Application.builder().token(self.token).build()

        # Command handlers
        app.add_handler(CommandHandler("start", self._on_start_command))
        app.add_handler(CommandHandler("help", self._on_help_command))
        app.add_handler(CommandHandler("new", self._on_new_command))
        app.add_handler(CommandHandler("link", self._on_link_command))
        app.add_handler(CommandHandler("charge", self._on_charge_command))

        # Inline button callbacks
        app.add_handler(CallbackQueryHandler(self._on_callback_query))

        # Message handlers
        app.add_handler(MessageHandler(filters.CONTACT, self._on_contact_message))
        app.add_handler(MessageHandler(filters.PHOTO, self._on_photo_message))
        app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), self._on_text_message))

        return app

    # ChannelAdapter Protocol implementations
    async def send_text(self, chat_id: str, text: str) -> bool:
        """Send HTML-formatted text message to Telegram chat with plain fallback on malformed markup."""
        try:
            await self.bot.send_message(
                chat_id=int(chat_id),
                text=text,
                parse_mode=ParseMode.HTML,
            )
            return True
        except BadRequest as e:
            logger.warning("Telegram HTML BadRequest for chat %s (%s); retrying plain text.", chat_id, e)
            try:
                from app.agent.templates import strip_html_tags

                await self.bot.send_message(
                    chat_id=int(chat_id),
                    text=strip_html_tags(text),
                )
                return True
            except Exception as inner_e:
                logger.exception("Plain fallback failed for chat %s: %s", chat_id, inner_e)
                return False
        except Exception as e:
            logger.exception("Failed to send telegram text to chat %s: %s", chat_id, e)
            return False

    async def send_contact_request(
        self,
        chat_id: str,
        text: str,
        button_label: str = "Share Phone Number",
    ) -> bool:
        """Send message with native Telegram contact-sharing button using HTML parse mode."""
        try:
            markup = ReplyKeyboardMarkup(
                [[KeyboardButton(text=button_label, request_contact=True)]],
                resize_keyboard=True,
                one_time_keyboard=True,
            )
            await self.bot.send_message(
                chat_id=int(chat_id),
                text=text,
                reply_markup=markup,
                parse_mode=ParseMode.HTML,
            )
            return True
        except Exception as e:
            logger.exception("Failed to send contact request to chat %s: %s", chat_id, e)
            return False

    async def send_typing(self, chat_id: str) -> None:
        """Send Telegram 'typing...' chat action."""
        try:
            await self.bot.send_chat_action(chat_id=int(chat_id), action=ChatAction.TYPING)
        except Exception:
            pass

    @contextlib.asynccontextmanager
    async def _typing_indicator(self, chat_id: str):
        """Continuously refresh 'typing...' indicator while async work is in progress."""
        stop_event = asyncio.Event()
        await self.send_typing(chat_id)

        async def _pulse() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=4.0)
                except asyncio.TimeoutError:
                    await self.send_typing(chat_id)

        task = asyncio.create_task(_pulse())
        try:
            yield
        finally:
            stop_event.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def send_photo(
        self,
        chat_id: str,
        photo: Union[str, bytes],
        caption: Optional[str] = None,
    ) -> bool:
        """Send photo to Telegram chat."""
        try:
            if isinstance(photo, str):
                if not os.path.exists(photo):
                    logger.error("Photo path does not exist: %s", photo)
                    return False
                with open(photo, "rb") as f:
                    await self.bot.send_photo(chat_id=int(chat_id), photo=f, caption=caption)
            else:
                bio = io.BytesIO(photo)
                bio.name = "photo.jpg"
                await self.bot.send_photo(chat_id=int(chat_id), photo=bio, caption=caption)
            return True
        except Exception as e:
            logger.exception("Failed to send telegram photo to chat %s: %s", chat_id, e)
            return False

    async def send_buttons(
        self,
        chat_id: str,
        text: str,
        buttons: List[Tuple[str, str]],
    ) -> bool:
        """Send message with inline keyboard buttons."""
        try:
            keyboard = []
            for label, val in buttons:
                if val.startswith("http://") or val.startswith("https://"):
                    keyboard.append([InlineKeyboardButton(text=label, url=val)])
                else:
                    keyboard.append([InlineKeyboardButton(text=label, callback_data=val)])
            markup = InlineKeyboardMarkup(keyboard)
            await self.bot.send_message(
                chat_id=int(chat_id),
                text=text,
                reply_markup=markup,
                parse_mode=ParseMode.HTML,
            )
            return True
        except Exception as e:
            logger.exception("Failed to send telegram buttons to chat %s: %s", chat_id, e)
            return False

    async def download_photo(self, photo_id: Any, dest_path: str) -> str:
        """Download photo file by Telegram file_id or PhotoSize object."""
        try:
            os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
            if hasattr(photo_id, "get_file"):
                tg_file = await photo_id.get_file()
            else:
                tg_file = await self.bot.get_file(str(photo_id))
            await tg_file.download_to_drive(custom_path=dest_path)
            return os.path.abspath(dest_path)
        except Exception as e:
            logger.exception("Failed to download telegram photo: %s", e)
            raise

    # Internal update handlers delegating directly to handle_incoming()
    async def _on_start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        chat_id = str(update.effective_chat.id)
        reply = await handle_incoming(
            channel="telegram",
            chat_id=chat_id,
            text="/start",
            adapter=self,
        )
        if reply and reply.get("text"):
            await self.send_text(chat_id=chat_id, text=reply["text"])

    async def _on_help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        chat_id = str(update.effective_chat.id)
        reply = await handle_incoming(
            channel="telegram",
            chat_id=chat_id,
            text="/help",
            adapter=self,
        )
        if reply and reply.get("text"):
            await self.send_text(chat_id=chat_id, text=reply["text"])

    async def _on_new_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        chat_id = str(update.effective_chat.id)
        reply = await handle_incoming(
            channel="telegram",
            chat_id=chat_id,
            text="/new",
            adapter=self,
        )
        if reply and reply.get("text"):
            await self.send_text(chat_id=chat_id, text=reply["text"])

    async def _on_link_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        chat_id = str(update.effective_chat.id)
        raw_text = update.message.text if update.message else "/link"
        reply = await handle_incoming(
            channel="telegram",
            chat_id=chat_id,
            text=raw_text,
            adapter=self,
        )
        if reply and reply.get("text"):
            await self.send_text(chat_id=chat_id, text=reply["text"])

    async def _on_charge_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        chat_id = str(update.effective_chat.id)
        raw_text = update.message.text if update.message else "/charge"
        reply = await handle_incoming(
            channel="telegram",
            chat_id=chat_id,
            text=raw_text,
            adapter=self,
        )
        if reply and reply.get("text"):
            await self.send_text(chat_id=chat_id, text=reply["text"])

    async def _on_callback_query(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not query or not query.data:
            return

        data = str(query.data)
        if data.startswith("decision:"):
            parts = data.split(":")
            if len(parts) >= 3:
                report_id = int(parts[1])
                action = parts[2]

                from app.db import SessionLocal
                from app.services.reports import apply_owner_decision

                db = SessionLocal()
                try:
                    if action == "dismiss":
                        rep = apply_owner_decision(db, report_id, decision="dismissed", damage_charge=0.0, adapter=self)
                        await query.answer("Dismissed successfully.")
                        await query.edit_message_text(f"✅ Damage findings for Booking #{rep.booking_id} dismissed. Rental closed. Invoice generated.")
                    elif action == "confirm":
                        await query.answer("Confirm damage selected.")
                        prompt_msg = (
                            f"⚠️ Confirm Damage for Report #{report_id}:\n\n"
                            f"Please reply with the damage charge using:\n"
                            f"/charge {report_id} <amount_in_inr>\n"
                            f"Example: /charge {report_id} 500"
                        )
                        await self.send_text(chat_id=str(query.message.chat_id), text=prompt_msg)
                finally:
                    db.close()
        elif data.startswith("draft:"):
            action = data.split(":", 1)[1].strip().lower()
            chat_id = str(query.message.chat_id) if query.message else str(update.effective_chat.id)
            await query.answer("Confirmed!" if action == "confirm" else "Ready to edit.")
            from app.services.conversation import handle_incoming

            cmd = "/draft_confirm" if action == "confirm" else "/draft_change"
            reply = await handle_incoming(
                channel="telegram",
                chat_id=chat_id,
                text=cmd,
                adapter=self,
            )
            if reply and reply.get("text") and not reply.get("already_sent"):
                await self.send_text(chat_id=chat_id, text=reply["text"])
        elif data.startswith("terms:"):
            action = data.split(":", 1)[1].strip().lower()
            chat_id = str(query.message.chat_id) if query.message else str(update.effective_chat.id)
            await query.answer("Recorded.")
            from app.services.conversation import handle_incoming

            cmd = "/terms_accept" if action == "accept" else "/terms_decline"
            reply = await handle_incoming(
                channel="telegram",
                chat_id=chat_id,
                text=cmd,
                adapter=self,
            )
            if reply and reply.get("text") and not reply.get("already_sent"):
                await self.send_text(chat_id=chat_id, text=reply["text"])

    async def _on_contact_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        if not update.message or not update.message.contact:
            return

        chat_id = str(update.effective_chat.id)
        contact = update.message.contact
        phone = contact.phone_number
        contact_name = " ".join(p for p in [contact.first_name, contact.last_name] if p).strip() or None

        async with self._typing_indicator(chat_id):
            reply = await handle_incoming(
                channel="telegram",
                chat_id=chat_id,
                contact_phone=phone,
                contact_name=contact_name,
                adapter=self,
            )
        if reply and reply.get("text") and not reply.get("already_sent"):
            await self.bot.send_message(
                chat_id=int(chat_id),
                text=reply["text"],
                reply_markup=ReplyKeyboardRemove(),
                parse_mode=ParseMode.HTML,
            )

    async def _on_text_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        if not update.message or not update.message.text:
            return

        chat_id = str(update.effective_chat.id)
        async with self._typing_indicator(chat_id):
            reply = await handle_incoming(
                channel="telegram",
                chat_id=chat_id,
                text=update.message.text,
                adapter=self,
            )
        if reply and reply.get("text") and not reply.get("already_sent"):
            await self.send_text(chat_id=chat_id, text=reply["text"])

    async def _on_photo_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from app.services.conversation import handle_incoming

        if not update.message or not update.message.photo:
            return

        chat_id = str(update.effective_chat.id)
        async with self._typing_indicator(chat_id):
            # Select the highest resolution photo version
            highest_res_photo = update.message.photo[-1]
            tg_file = await highest_res_photo.get_file()
            photo_bytes = await tg_file.download_as_bytearray()

            reply = await handle_incoming(
                channel="telegram",
                chat_id=chat_id,
                photo=bytes(photo_bytes),
                adapter=self,
            )
        if reply and reply.get("text") and not reply.get("already_sent"):
            await self.send_text(chat_id=chat_id, text=reply["text"])

    def run_polling(self) -> None:
        """Start polling runner in the current process."""
        if not self._app:
            self._app = self.build_application()
        logger.info("Starting Telegram bot polling...")
        self._app.run_polling()
