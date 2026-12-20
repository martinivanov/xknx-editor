"""Offline regression vectors for System B association selection."""

from __future__ import annotations

from binascii import crc_hqx
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from xknx.telegram.apci import PropertyDescriptionResponse

from xknxeditor.download.download import _device_association_format
from xknxeditor.download.errors import ImageError, VerificationError
from xknxeditor.download.image import DownloadImage, RelativeSegment
from xknxeditor.download.load_state import LoadState
from xknxeditor.download.programmer import DeviceProgrammer
from xknxeditor.download.scope import DownloadScope
from xknxeditor.download.tables import Association

_BASE = bytes.fromhex("0449064b064e014f0350025102540a610b630b6605670769076c086d096f0972")
_RETRY = bytes.fromhex(
    "0701080209090449064b064e014f0350025102540c610d630d6605670969096c0a6d0b6f0b72"
)


def _image(pairs: bytes) -> DownloadImage:
    links = tuple(
        Association(i - 1, n) for i, n in zip(pairs[::2], pairs[1::2], strict=True)
    )
    data = len(links).to_bytes(2, "big") + pairs
    table = RelativeSegment(2, data, associations=links)
    return DownloadImage(segments=(), properties=(), relative_segments=(table,))


class LoadedAssociations(IsolatedAsyncioTestCase):
    """Use real descriptor decoding and image adaptation with read-only bus doubles."""

    async def _adapt(self, pdt: int, data: bytes, mcb: bytes, pairs: bytes) -> bytes:
        manager = AsyncMock()
        connection = manager.open.return_value
        connection.request.return_value = Mock(
            payload=PropertyDescriptionResponse(
                object_index=2,
                property_id=23,
                property_index=0,
                type_=pdt,
                max_count=100,
                access=0x3F,
            )
        )
        with (
            patch(
                "xknxeditor.download.download._connection_manager", return_value=manager
            ),
            patch.object(DeviceProgrammer, "locate_object", return_value=2),
            patch.object(
                DeviceProgrammer, "read_load_state", return_value=LoadState.LOADED
            ),
            patch.object(DeviceProgrammer, "read_table_reference", return_value=256),
            patch.object(DeviceProgrammer, "read_property", return_value=mcb),
            patch.object(
                DeviceProgrammer, "read_memory", side_effect=[data[:2], data[2:]]
            ),
        ):
            try:
                image = await _device_association_format(
                    Mock(), Mock(), None, _image(pairs), DownloadScope.GROUP_COMMUNICATION
                )
            finally:
                manager.close.assert_awaited_once()
                connection.send_data.assert_not_called()
        table = image.relative_segment(2)
        assert table is not None
        return table.data

    async def test_loaded_width_and_raw_image(self) -> None:
        for pairs, wide, crc in (
            (_BASE, True, 0xD262),
            (_BASE, False, 0x74D3),
            (_RETRY, True, 0x8023),
            (_RETRY, False, 0x284B),
        ):
            body = b"".join(bytes((0, v)) for v in pairs) if wide else pairs
            data = (len(pairs) // 2).to_bytes(2, "big") + body
            self.assertEqual(crc_hqx(data, 0xFFFF), crc)
            mcb = len(data).to_bytes(4, "big") + b"\x00\x32" + crc.to_bytes(2, "big")
            for pdt in (0x12, 0x14, 0x3F):
                with self.subTest(crc=crc, pdt=pdt):
                    self.assertEqual(await self._adapt(pdt, data, mcb, pairs), data)

    async def test_change_link_count_preserves_loaded_width(self) -> None:
        data = b"\x00\x10" + b"".join(bytes((0, v)) for v in _BASE)
        mcb = bytes.fromhex("000000420032d262")
        result = await self._adapt(0x12, data, mcb, _RETRY)
        self.assertEqual(len(result), 78)
        self.assertEqual(crc_hqx(result, 0xFFFF), 0x8023)

    async def test_empty_uses_description(self) -> None:
        empty = bytes(2)
        mcb = bytes.fromhex("0000000200321d0f")
        self.assertEqual(await self._adapt(0x12, empty, mcb, _BASE), b"\x00\x10" + _BASE)
        wide = await self._adapt(0x14, empty, mcb, _BASE)
        self.assertEqual(len(wide), 66)
        self.assertEqual(crc_hqx(wide, 0xFFFF), 0xD262)
        with self.assertRaises(ImageError):
            await self._adapt(0x3F, empty, mcb, _BASE)

    async def test_invalid_loaded_evidence_stops_download(self) -> None:
        data = b"\x00\x10" + _BASE
        valid = bytes.fromhex("00000022003274d3")
        for raw, mcb in (
            (data, b""),
            (data, valid[:-1]),
            (data, bytes.fromhex("00000022013274d3")),
            (data, bytes.fromhex("00000023003274d3")),
            (data, bytes.fromhex("00000022003274d2")),
            (data[:-1], valid),
            (b"\x00\x11" + _BASE, valid),
        ):
            with self.subTest(mcb=mcb, raw=raw), self.assertRaises(VerificationError):
                await self._adapt(0x12, raw, mcb, _BASE)
