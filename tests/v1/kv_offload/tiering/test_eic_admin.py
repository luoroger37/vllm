# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from vllm.v1.kv_offload.tiering.eic import EicAdminOperations


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("mdel", (sentinel.keys,)),
        ("mttl", (sentinel.keys,)),
        ("stat_cluster", ()),
        ("create_keyset", ("test-keyset",)),
        ("get_keyset", ("test-keyset",)),
        ("exist_keyset", ("test-keyset",)),
        ("delete_keyset", ("test-keyset",)),
        ("modify_keyset", ("test-keyset",)),
        ("list_keysets", ()),
        ("list_keys_in_keyset", ()),
    ],
)
def test_forwards_sdk_options_and_preserves_result(name, args):
    method = Mock(return_value=(sentinel.status, sentinel.outcome))
    client = SimpleNamespace(**{name: method})
    admin = EicAdminOperations(client, SimpleNamespace())

    assert getattr(admin, name)(*args, sentinel.option) is method.return_value
    method.assert_called_once_with(*args, sentinel.option)


@pytest.mark.cpu_test
def test_expire_prefers_python_api_when_available():
    method = Mock(return_value=(sentinel.status, sentinel.outcome))
    admin = EicAdminOperations(SimpleNamespace(mexpire=method), SimpleNamespace())

    assert admin.mexpire(sentinel.keys, 30, sentinel.option) is method.return_value
    method.assert_called_once_with(sentinel.keys, 30, sentinel.option)


@pytest.mark.cpu_test
@pytest.mark.parametrize("explicit_options", [False, True])
def test_expire_uses_native_sdk_173_adapter(explicit_options):
    method = Mock(return_value=sentinel.status)
    sdk = SimpleNamespace(
        ExpireOption=Mock(return_value=sentinel.option),
        ExpireOutcome=Mock(return_value=sentinel.outcome),
    )
    client = SimpleNamespace(obj=SimpleNamespace(mexpire=method))
    admin = EicAdminOperations(client, sdk)

    option = sentinel.option if explicit_options else None
    assert admin.mexpire(sentinel.keys, 30, option) == (
        sentinel.status,
        sentinel.outcome,
    )
    method.assert_called_once_with(sentinel.keys, 30, sentinel.option, sentinel.outcome)
    assert sdk.ExpireOption.call_count == int(not explicit_options)


@pytest.mark.cpu_test
def test_unsupported_methods_report_missing_capability():
    admin = EicAdminOperations(SimpleNamespace(), SimpleNamespace())

    with pytest.raises(NotImplementedError, match="list_keysets"):
        admin.list_keysets()
    with pytest.raises(NotImplementedError, match="mexpire"):
        admin.mexpire(sentinel.keys, 30)
