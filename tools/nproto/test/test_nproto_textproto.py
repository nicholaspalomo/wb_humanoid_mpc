# Copyright (c) 2026, Nicholas Palomo. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


"""The Python textproto parser: the inputs of //tools/nproto/test:test_textproto, answered as the C++ parser answers them.

Positions and the retired-field and header messages are the C++ parser's to the character; the wording of the other
problems is text_format's, so only their position is compared.
"""

import importlib
import os
import tempfile
import unittest

from google.protobuf import descriptor_pb2
from google.protobuf import descriptor_pool
from google.protobuf import message as message_module
from google.protobuf import message_factory
from google.protobuf import text_format

import nproto_textproto

# The test protos' modules exist in Bazel's output only (:test_py_protos), under the source package tools.nproto.test,
# where the linters cannot see them: imported by name.
defaults_pb2 = importlib.import_module("tools.nproto.test.defaults_pb2")
oneofs_pb2 = importlib.import_module("tools.nproto.test.oneofs_pb2")
renamed_pb2 = importlib.import_module("tools.nproto.test.renamed_pb2")
retired_pb2 = importlib.import_module("tools.nproto.test.retired_pb2")
scalars_pb2 = importlib.import_module("tools.nproto.test.scalars_pb2")

SCALARS_FILE = "tools/nproto/test/testdata/scalars.textproto"


class ParserTestCase(unittest.TestCase):
    """The assertion the tests share."""

    def assert_invalid(
        self,
        text: str,
        message: message_module.Message,
        source: str,
        expected: str,
    ) -> None:
        """Parsing `text` into `message` fails with an error containing `expected`."""
        with self.assertRaises(nproto_textproto.TextprotoError) as caught:
            nproto_textproto.parse_textproto(text, message, source)
        self.assertIn(expected, str(caught.exception))

    def error(
        self, text: str, message: message_module.Message, source: str
    ) -> str:
        """The error of parsing `text` into `message`."""
        with self.assertRaises(nproto_textproto.TextprotoError) as caught:
            nproto_textproto.parse_textproto(text, message, source)
        return str(caught.exception)


class TextprotoTest(ParserTestCase):
    def test_a_file_that_matches_the_schema_parses(self):
        scalars = nproto_textproto.load_textproto(
            SCALARS_FILE, scalars_pb2.Scalars
        )
        self.assertEqual(scalars.double_value, 1.5)
        self.assertEqual(scalars.uint64_value, 18000000000)
        self.assertEqual(scalars.string_value, "a configuration value")
        self.assertEqual(scalars.bytes_value, b"\001\002")

    def test_an_unknown_field_is_an_error_with_its_line_and_column(self):
        self.assert_invalid(
            "double_value: 1.5\n  doubel_value: 2\n",
            scalars_pb2.Scalars(),
            "config.textproto",
            "config.textproto:2:3: ",
        )
        self.assert_invalid(
            "# A comment.\nscalars { int32_value: 1 bogus: 2 }\n",
            oneofs_pb2.Oneofs(),
            "nested.textproto",
            'nested.textproto:2:26: Message type "nproto_test.Scalars" has no'
            ' field named "bogus".',
        )
        self.assert_invalid(
            "int32_value: 1\nbogus",
            scalars_pb2.Scalars(),
            "end.textproto",
            "end.textproto:2:1: ",
        )
        self.assert_invalid(
            "scalars {\n  bogus {}\n}\n",
            oneofs_pb2.Oneofs(),
            "message.textproto",
            "message.textproto:2:3: ",
        )
        # Columns count characters, as the C++ parser's do: a tab is one, and so is a character of several bytes.
        self.assert_invalid(
            "\tbogus: 1\n",
            scalars_pb2.Scalars(),
            "tab.textproto",
            "tab.textproto:1:2: ",
        )
        self.assert_invalid(
            'string_value: "\u00c4" bogus: 1\n',
            scalars_pb2.Scalars(),
            "utf8.textproto",
            "utf8.textproto:1:19: ",
        )

    def test_a_value_of_the_wrong_type_is_an_error_with_its_line_and_column(
        self,
    ):
        self.assert_invalid(
            'int32_value: "seven"\n',
            scalars_pb2.Scalars(),
            "config.textproto",
            "config.textproto:1:14: ",
        )
        self.assert_invalid(
            "\nint32_value: 3000000000\n",
            scalars_pb2.Scalars(),
            "config.textproto",
            "config.textproto:2:14: ",
        )
        self.assert_invalid(
            "bool_value: maybe\n",
            scalars_pb2.Scalars(),
            "config.textproto",
            "config.textproto:1:13: ",
        )
        self.assert_invalid(
            "severity: SEVERITY_NOPE\n",
            oneofs_pb2.Oneofs(),
            "config.textproto",
            "config.textproto:1:11: ",
        )

    def test_other_mistakes_are_errors_too(self):
        # A non-repeated field given twice, at its name as the C++ parser reports it.
        self.assert_invalid(
            "int32_value: 1\nint32_value: 2\n",
            scalars_pb2.Scalars(),
            "twice.textproto",
            "twice.textproto:2:1: ",
        )
        # Two alternatives of one oneof.
        self.assert_invalid(
            "radius: 1\n  side: 2\n",
            oneofs_pb2.Oneofs(),
            "oneof.textproto",
            "oneof.textproto:2:3: ",
        )
        # A syntax error.
        self.assert_invalid(
            "int32_value 1\n",
            scalars_pb2.Scalars(),
            "syntax.textproto",
            "syntax.textproto:1:",
        )
        # A missing proto2 required field has no position.
        error = self.error(
            "count: 1\n", defaults_pb2.Defaults(), "required.textproto"
        )
        self.assertTrue(error.startswith("required.textproto: "), error)
        self.assertIn("required_count", error)
        # A field number instead of a name.
        self.assert_invalid(
            "3: 1\n",
            scalars_pb2.Scalars(),
            "number.textproto",
            "number.textproto:1:",
        )

    def test_a_deprecated_field_is_an_error_at_its_name(self):
        # The C++ parser treats text_format's deprecation warning as an error; text_format has no such warning, so the
        # Python parser looks for the field itself.
        file_proto = text_format.Parse(
            'name: "deprecated_test.proto" package: "deprecated_test" syntax:'
            ' "proto3" message_type { name: "Gains" field { name: "kp" number:'
            " 1 type: TYPE_DOUBLE label: LABEL_OPTIONAL } field { name:"
            ' "old_kp" number: 2 type: TYPE_DOUBLE label: LABEL_OPTIONAL'
            ' options { deprecated: true } } field { name: "inner" number: 3'
            " type: TYPE_MESSAGE label: LABEL_OPTIONAL type_name:"
            ' ".deprecated_test.Gains" } }',
            descriptor_pb2.FileDescriptorProto(),
        )
        pool = descriptor_pool.DescriptorPool()
        pool.Add(file_proto)
        gains_class = message_factory.GetMessageClass(
            pool.FindMessageTypeByName("deprecated_test.Gains")
        )
        self.assertEqual(
            self.error(
                "kp: 1\ninner {\n  kp: 2 old_kp: 3\n}\n",
                gains_class(),
                "gains.textproto",
            ),
            "gains.textproto:3:9: text format contains deprecated field"
            ' "old_kp"',
        )
        nproto_textproto.parse_textproto(
            "kp: 1 inner { kp: 2 }", gains_class(), "gains.textproto"
        )

    def test_a_missing_file_names_its_path(self):
        path = "tools/nproto/test/testdata/no_such_file.textproto"
        with self.assertRaises(FileNotFoundError) as caught:
            nproto_textproto.load_textproto(path, scalars_pb2.Scalars)
        self.assertIn(path, str(caught.exception))

    def test_parsing_replaces_the_message(self):
        message = scalars_pb2.Scalars(int64_value=5)
        nproto_textproto.parse_textproto("int32_value: 1", message, "inline")
        self.assertEqual(message.int32_value, 1)
        self.assertEqual(message.int64_value, 0)


class RetiredFieldTest(ParserTestCase):
    def test_a_retired_name_is_answered_with_its_replacement(self):
        self.assertEqual(
            self.error(
                'switches: "a"\nuse_old_switch: true\n',
                retired_pb2.Retired(),
                "retired.textproto",
            ),
            "retired.textproto:2:1: 'use_old_switch' is retired: list"
            " old_switch under switches",
        )

    def test_every_spelling_of_the_name_hits_and_the_position_is_kept(self):
        self.assertEqual(
            self.error(
                "  useOldSwitch: 1\n", retired_pb2.Retired(), "camel.textproto"
            ),
            "camel.textproto:1:3: 'useOldSwitch' is retired: list old_switch"
            " under switches",
        )
        self.assertEqual(
            self.error(
                "step_width: 0.1 legacy_gain: 2\n",
                retired_pb2.Retired(),
                "snake.textproto",
            ),
            "snake.textproto:1:17: 'legacy_gain' is retired: set block.gain"
            " instead",
        )

    def test_an_unknown_name_keeps_the_plain_error(self):
        self.assertEqual(
            self.error("bogus: 1\n", retired_pb2.Retired(), "plain.textproto"),
            'plain.textproto:1:1: Message type "nproto_test.Retired" has no'
            ' field named "bogus".',
        )

    def test_a_snake_cased_field_is_suggested(self):
        self.assertEqual(
            self.error(
                "stepWidth: 0.2\n", retired_pb2.Retired(), "suggest.textproto"
            ),
            'suggest.textproto:1:1: Message type "nproto_test.Retired" has no'
            ' field named "stepWidth". Did you mean "step_width"?',
        )

    def test_the_layout_hint_ends_every_unknown_field_of_its_message(self):
        self.assertEqual(
            self.error(
                "block {\n  flat_gain: 1\n}\n",
                retired_pb2.Retired(),
                "layout.textproto",
            ),
            'layout.textproto:2:3: Message type "nproto_test.Retired.Block" has'
            ' no field named "flat_gain". (the flat keys moved into block,'
            " tools/nproto/README.md)",
        )

    def test_the_options_are_readable(self):
        self.assertEqual(
            nproto_textproto.retired_fields(retired_pb2.Retired.DESCRIPTOR),
            [
                ("use_old_switch", "list old_switch under switches"),
                ("legacyGain", "set block.gain instead"),
            ],
        )
        self.assertEqual(
            nproto_textproto.layout_hint(retired_pb2.Retired.DESCRIPTOR), ""
        )


class ParseErrorTest(unittest.TestCase):
    def test_the_location_prefix_is_replaced_by_the_source(self):
        error = text_format.ParseError("bad value", line=3, column=7)
        self.assertEqual(str(error), "3:7 : bad value")
        self.assertEqual(
            nproto_textproto.parse_error_problem(error), "bad value"
        )
        self.assertEqual(
            nproto_textproto.format_parse_error(error, "a.textproto"),
            "a.textproto:3:7: bad value",
        )

    def test_a_line_without_a_column(self):
        error = text_format.ParseError("bad value", line=3)
        self.assertEqual(
            nproto_textproto.format_parse_error(error, "a.textproto"),
            "a.textproto:3: bad value",
        )

    def test_an_error_without_a_position(self):
        error = text_format.ParseError("bad value")
        self.assertEqual(
            nproto_textproto.format_parse_error(error, "a.textproto"),
            "a.textproto: bad value",
        )


class HeaderTest(ParserTestCase):
    TEXT = (
        "# proto-file: tools/nproto/test/scalars.proto\n# proto-message:"
        " nproto_test.Scalars\n\nint32_value: 1\n"
    )

    def test_a_file_of_another_message_is_refused(self):
        self.assertEqual(
            self.error(self.TEXT, oneofs_pb2.Oneofs(), "scalars.textproto"),
            "scalars.textproto:2:1: scalars.textproto is a nproto_test.Scalars"
            " (its '# proto-message:' header), not a nproto_test.Oneofs",
        )
        # The message the header names parses, and so does a file without a header.
        nproto_textproto.parse_textproto(
            self.TEXT, scalars_pb2.Scalars(), "scalars.textproto"
        )
        nproto_textproto.parse_textproto(
            "radius: 1\n", oneofs_pb2.Oneofs(), "no_header.textproto"
        )

    def test_only_the_leading_comment_block_is_the_header(self):
        nproto_textproto.parse_textproto(
            "# A comment.\n\nradius: 1\n# proto-message: nproto_test.Scalars\n",
            oneofs_pb2.Oneofs(),
            "later.textproto",
        )
        self.assertEqual(
            nproto_textproto.header_message(self.TEXT),
            (2, "nproto_test.Scalars"),
        )
        self.assertIsNone(
            nproto_textproto.header_message("x: 1\n# proto-message: a.B\n")
        )

    def test_the_shipped_test_file_names_its_message(self):
        with open(SCALARS_FILE, encoding="utf-8") as file:
            self.assertEqual(
                nproto_textproto.header_message(file.read()),
                (2, "nproto_test.Scalars"),
            )
        self.assertTrue(os.path.isfile(SCALARS_FILE))


class FormerPackageTest(ParserTestCase):
    """A header that gives the full name a message had before its package was renamed (nproto.former_package)."""

    OLD = "# proto-message: nproto_former_test.Renamed\ngain: 2.5\n"
    NEW = "# proto-message: nproto_test.Renamed\ngain: 2.5\n"

    def test_the_old_and_the_new_header_load(self):
        for text in (self.OLD, self.NEW):
            with self.subTest(text=text):
                message = renamed_pb2.Renamed()
                nproto_textproto.parse_textproto(
                    text, message, "renamed.textproto"
                )
                self.assertEqual(message.gain, 2.5)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "renamed.textproto")
            with open(path, "w", encoding="utf-8") as file:
                file.write(self.OLD)
            self.assertEqual(
                nproto_textproto.load_textproto(path, renamed_pb2.Renamed).gain,
                2.5,
            )

    def test_an_unrelated_package_is_refused(self):
        self.assertEqual(
            self.error(
                "# proto-message: other_package.Renamed\ngain: 1\n",
                renamed_pb2.Renamed(),
                "other.textproto",
            ),
            "other.textproto:1:1: other.textproto is a other_package.Renamed"
            " (its '# proto-message:' header), not a nproto_test.Renamed",
        )
        for name in (
            "nproto_former_test.Scalars",
            "nproto_former_testRenamed",
            "nproto_former_test.Renamed.Inner",
            "nproto_former.Renamed",
        ):
            with self.subTest(name=name):
                self.assertFalse(
                    nproto_textproto.header_names_message(
                        name, renamed_pb2.Renamed.DESCRIPTOR
                    )
                )

    def test_a_file_without_the_option_refuses_the_old_name(self):
        self.assertEqual(
            nproto_textproto.former_package(scalars_pb2.Scalars.DESCRIPTOR), ""
        )
        self.assertEqual(
            self.error(
                "# proto-message: nproto_former_test.Scalars\nint32_value: 1\n",
                scalars_pb2.Scalars(),
                "scalars.textproto",
            ),
            "scalars.textproto:1:1: scalars.textproto is a"
            " nproto_former_test.Scalars (its '# proto-message:' header), not"
            " a nproto_test.Scalars",
        )

    def test_the_option_is_readable(self):
        self.assertEqual(
            nproto_textproto.former_package(renamed_pb2.Renamed.DESCRIPTOR),
            "nproto_former_test",
        )
        self.assertTrue(
            nproto_textproto.header_names_message(
                "nproto_former_test.Renamed", renamed_pb2.Renamed.DESCRIPTOR
            )
        )

    def test_the_canonical_header_text_gives_the_current_name(self):
        descriptor = renamed_pb2.Renamed.DESCRIPTOR
        old = "# A comment.\n#  proto-message:  nproto_former_test.Renamed \ngain: 2.5\n"
        self.assertEqual(
            nproto_textproto.canonical_header_text(old, descriptor),
            "# A comment.\n#  proto-message:  nproto_test.Renamed \ngain: 2.5\n",
        )
        # The current name, another message, no header and a header-like comment after the first field stay.
        for text in (
            self.NEW,
            "# proto-message: other_package.Renamed\ngain: 1\n",
            "gain: 1\n",
            "gain: 1\n# proto-message: nproto_former_test.Renamed\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    nproto_textproto.canonical_header_text(text, descriptor),
                    text,
                )


class FileHeaderTest(unittest.TestCase):
    def test_a_file_that_names_no_message_is_refused(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".textproto", delete=False, encoding="utf-8"
        ) as handle:
            handle.write("# A comment.\nint32_value: 1\n")
            path = handle.name
        self.addCleanup(os.remove, path)
        with self.assertRaises(nproto_textproto.TextprotoError) as caught:
            nproto_textproto.load_textproto(path, scalars_pb2.Scalars)
        # The C++ parser's words (tools/nproto/test/testTextproto.cpp, AFileThatNamesNoMessageIsRefused).
        self.assertEqual(
            str(caught.exception),
            f"{path}:1:1: {path} names no schema: a configuration file opens"
            " with '# proto-message: nproto_test.Scalars' in its leading"
            " comment block",
        )

    def test_a_written_file_names_its_schema_and_loads_back(self):
        scalars = scalars_pb2.Scalars(int32_value=7, string_value="seven")
        text = nproto_textproto.file_text(scalars)
        self.assertTrue(
            text.startswith("# proto-message: nproto_test.Scalars\n"), text
        )
        with tempfile.NamedTemporaryFile(
            "w", suffix=".textproto", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(text)
            path = handle.name
        self.addCleanup(os.remove, path)
        self.assertEqual(
            nproto_textproto.load_textproto(path, scalars_pb2.Scalars), scalars
        )
        with self.assertRaises(nproto_textproto.TextprotoError):
            nproto_textproto.load_textproto(path, oneofs_pb2.Oneofs)

    def test_the_header_is_looked_for_in_the_leading_comment_block_only(self):
        check = nproto_textproto.check_proto_message_header
        with self.assertRaises(nproto_textproto.TextprotoError):
            check("int32_value: 1\n", scalars_pb2.Scalars(), "text")
        with self.assertRaises(nproto_textproto.TextprotoError):
            check(
                "int32_value: 1\n# proto-message: nproto_test.Scalars\n",
                scalars_pb2.Scalars(),
                "text",
            )
        check(
            "\n# A comment.\n  # proto-message:"
            " nproto_test.Scalars\nint32_value: 1\n",
            scalars_pb2.Scalars(),
            "text",
        )
        # Text from memory needs no header.
        nproto_textproto.parse_textproto(
            "int32_value: 1\n", scalars_pb2.Scalars(), "inline"
        )


class ReadTextprotoFileTest(unittest.TestCase):
    def test_non_utf8_file_raises_textproto_error_with_position_and_description(
        self,
    ):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"double_value: 1.0\n\xff\xfe")
            path = handle.name
        self.addCleanup(os.remove, path)

        with self.assertRaises(nproto_textproto.TextprotoError) as error:
            nproto_textproto.read_textproto_file(path)
        self.assertIn(
            f"{path}:1:1: cannot decode as UTF-8:", str(error.exception)
        )

        with self.assertRaises(nproto_textproto.TextprotoError) as error:
            nproto_textproto.load_textproto(path, scalars_pb2.Scalars)
        self.assertIn(
            f"{path}:1:1: cannot decode as UTF-8:", str(error.exception)
        )


if __name__ == "__main__":
    unittest.main()
