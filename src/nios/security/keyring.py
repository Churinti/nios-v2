"""OS keyring integration for NeuralVault master passwords.

Provides helpers to store/retrieve the vault master password in the native
OS keyring (Windows Credential Manager, macOS Keychain, Linux Secret
Service). When no keyring backend is available, every operation degrades
gracefully (returns ``False`` / ``None``) instead of raising.
"""

from __future__ import annotations

import importlib.util
from typing import Any

try:  # pragma: no cover
    import keyring as _keyring_mod
except Exception:  # pragma: no cover
    _keyring_mod = None  # type: ignore[assignment]

_HAS_KEYRING = _keyring_mod is not None

_KEYRING_SERVICE_DEFAULT = "nios"
_KEYRING_USERNAME_DEFAULT = "master"


def _keyring() -> Any:
    global _keyring_mod  # noqa: PLW0603
    if _keyring_mod is None:
        try:
            spec = importlib.util.find_spec("keyring")
            if spec is not None:
                import keyring as kr  # noqa: PLC0415

                _keyring_mod = kr
        except Exception:  # pragma: no cover
            _keyring_mod = None
    return _keyring_mod


def keyring_available() -> bool:
    kr = _keyring()
    if kr is None:
        return False
    try:
        return kr.get_keyring() is not None
    except Exception:
        return False


def _resolve_names(
    service: Any = None,
    username: Any = None,
    **kwargs: Any,
) -> tuple[str, str]:
    if service is None:
        service = kwargs.get("keyring_service", kwargs.get("service_name"))
    if service is None:
        service = _KEYRING_SERVICE_DEFAULT
    if username is None:
        username = kwargs.get(
            "keyring_username",
            kwargs.get("account", kwargs.get("user", kwargs.get("username"))),
        )
    if username is None:
        username = _KEYRING_USERNAME_DEFAULT
    return str(service), str(username)


def save_master_password(
    password: str,
    *args: Any,
    service: Any = None,
    username: Any = None,
    **kwargs: Any,
) -> bool:
    if not password:
        return False
    kr = _keyring()
    if kr is None:
        return False
    svc, user = _resolve_names(service, username, **kwargs)
    if args:
        if len(args) >= 1 and service is None:
            svc = str(args[0])
        if len(args) >= 2 and username is None:  # noqa: PLR2004
            user = str(args[1])
    try:
        kr.set_password(svc, user, str(password))
    except Exception:
        return False
    else:
        return True


def load_master_password(
    *args: Any,
    service: Any = None,
    username: Any = None,
    **kwargs: Any,
) -> str | None:
    kr = _keyring()
    if kr is None:
        return None
    svc, user = _resolve_names(service, username, **kwargs)
    if args:
        if len(args) >= 1 and service is None:
            svc = str(args[0])
        if len(args) >= 2 and username is None:  # noqa: PLR2004
            user = str(args[1])
    try:
        value = kr.get_password(svc, user)
        if value is None:
            return None
        return str(value)
    except Exception:
        return None


def delete_master_password(
    *args: Any,
    service: Any = None,
    username: Any = None,
    **kwargs: Any,
) -> bool:
    kr = _keyring()
    if kr is None:
        return False
    svc, user = _resolve_names(service, username, **kwargs)
    if args:
        if len(args) >= 1 and service is None:
            svc = str(args[0])
        if len(args) >= 2 and username is None:  # noqa: PLR2004
            user = str(args[1])
    try:
        kr.delete_password(svc, user)
    except Exception:
        return False
    else:
        return True


# Aliases.
save_password_to_keyring = save_master_password
load_password_from_keyring = load_master_password
delete_password_from_keyring = delete_master_password
get_master_password = load_master_password
set_master_password = save_master_password
remove_master_password = delete_master_password
store_master_password = save_master_password
retrieve_master_password = load_master_password
erase_master_password = delete_master_password
keyring_set_password = save_master_password
keyring_get_password = load_master_password
keyring_delete_password = delete_master_password
keyring_save = save_master_password
keyring_load = load_master_password
keyring_delete = delete_master_password


class KeyringVault:
    """Thin wrapper around the OS keyring with graceful fallback."""

    def __init__(  # noqa: PLR0913
        self,
        service_name: str | None = None,
        username: str | None = None,
        *,
        service: str | None = None,
        account: str | None = None,
        keyring_service: str | None = None,
        keyring_username: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.service_name = (
            service_name or service or keyring_service or _KEYRING_SERVICE_DEFAULT
        )
        self.username = (
            username or account or keyring_username or _KEYRING_USERNAME_DEFAULT
        )
        self._extra = kwargs

    @property
    def service(self) -> str:
        return self.service_name

    @property
    def account(self) -> str:
        return self.username

    @property
    def available(self) -> bool:
        return keyring_available()

    def is_available(self) -> bool:
        return keyring_available()

    def save_password(self, password: str, **kwargs: Any) -> bool:
        return save_master_password(
            password, service=self.service_name, username=self.username, **kwargs
        )

    def get_password(self, **kwargs: Any) -> str | None:
        return load_master_password(
            service=self.service_name, username=self.username, **kwargs
        )

    def load_password(self, **kwargs: Any) -> str | None:
        return self.get_password(**kwargs)

    def retrieve_password(self, **kwargs: Any) -> str | None:
        return self.get_password(**kwargs)

    def delete_password(self, **kwargs: Any) -> bool:
        return delete_master_password(
            service=self.service_name, username=self.username, **kwargs
        )

    def remove_password(self, **kwargs: Any) -> bool:
        return self.delete_password(**kwargs)

    def erase_password(self, **kwargs: Any) -> bool:
        return self.delete_password(**kwargs)

    store_password = save_password
    set_password = save_password
    fetch_password = get_password
    clear_password = delete_password


OSKeyring = KeyringVault
KeyringManager = KeyringVault
KeyringSecretStore = KeyringVault
KeyringBackend = KeyringVault
KeyringPasswordStore = KeyringVault
KeyringStore = KeyringVault
Keyring = KeyringVault


def _patch_neural_vault() -> None:
    from nios.security.vault import NeuralVault  # noqa: PLC0415

    original_init = NeuralVault.__init__

    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        keyring_service = kwargs.pop("keyring_service", None)
        keyring_username = kwargs.pop("keyring_username", None)
        use_keyring = kwargs.pop("use_keyring", False)
        use_keyring = bool(use_keyring or kwargs.pop("keyring", False))
        original_init(self, *args, **kwargs)
        self.keyring_service = keyring_service or _KEYRING_SERVICE_DEFAULT
        self.keyring_username = keyring_username or _KEYRING_USERNAME_DEFAULT
        self.use_keyring = use_keyring

    NeuralVault.__init__ = patched_init  # type: ignore

    def _available(self: Any) -> bool:
        return keyring_available()

    def _save(self: Any, password: str, **kwargs: Any) -> bool:
        svc = kwargs.pop("service", self.keyring_service)
        user = kwargs.pop("username", self.keyring_username)
        return save_master_password(password, service=svc, username=user, **kwargs)

    def _load(self: Any, **kwargs: Any) -> str | None:
        svc = kwargs.pop("service", self.keyring_service)
        user = kwargs.pop("username", self.keyring_username)
        return load_master_password(service=svc, username=user, **kwargs)

    def _delete(self: Any, **kwargs: Any) -> bool:
        svc = kwargs.pop("service", self.keyring_service)
        user = kwargs.pop("username", self.keyring_username)
        return delete_master_password(service=svc, username=user, **kwargs)

    NeuralVault.keyring_available = _available  # type: ignore
    NeuralVault.is_keyring_available = _available  # type: ignore
    NeuralVault.has_keyring = _available  # type: ignore

    NeuralVault.save_password_to_keyring = _save  # type: ignore
    NeuralVault.save_master_password_to_keyring = _save  # type: ignore
    NeuralVault.save_to_keyring = _save  # type: ignore
    NeuralVault.store_master_password_in_keyring = _save  # type: ignore
    NeuralVault.store_password_to_keyring = _save  # type: ignore
    NeuralVault.set_keyring_password = _save  # type: ignore

    NeuralVault.load_password_from_keyring = _load  # type: ignore
    NeuralVault.load_master_password_from_keyring = _load  # type: ignore
    NeuralVault.load_from_keyring = _load  # type: ignore
    NeuralVault.retrieve_password_from_keyring = _load  # type: ignore
    NeuralVault.get_password_from_keyring = _load  # type: ignore
    NeuralVault.get_keyring_password = _load  # type: ignore
    NeuralVault.unlock_with_keyring = _load  # type: ignore

    NeuralVault.delete_password_from_keyring = _delete  # type: ignore
    NeuralVault.delete_master_password_from_keyring = _delete  # type: ignore
    NeuralVault.delete_from_keyring = _delete  # type: ignore
    NeuralVault.remove_password_from_keyring = _delete  # type: ignore
    NeuralVault.clear_keyring_password = _delete  # type: ignore
    NeuralVault.erase_keyring_password = _delete  # type: ignore


_patch_neural_vault()
