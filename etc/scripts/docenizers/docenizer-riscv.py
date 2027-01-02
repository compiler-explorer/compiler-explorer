#!/usr/bin/env python3
import argparse
import html
import io
import json
import os
import tarfile
from collections import defaultdict

import requests
import yaml
import sys
import re

#opcodes_yaml = "https://five-embeddev.github.io/riscv-docs-html/opcodes.yaml"
opcodes_yaml = "https://five-embeddev.github.io/riscv-docs-html/opcodes.yaml"
htmlhost = "https://five-embeddev.github.io/riscv-docs-html/"
instructionsets_data = "https://instructionsets.com/data/riscv.json"
instructionsets_host = "https://instructionsets.com/risc-v/"
riscv_opcodes_data = "https://github.com/riscv/riscv-opcodes/archive/refs/heads/master.tar.gz"

# Records in the InstructionSets data that describe instructions which are not part of the ratified ISA
SUPPLEMENT_SKIPPED_OPCODES = {"URET"}
SUPPLEMENT_SKIPPED_EXTENSION_MARKERS = ("draft",)

# riscv-opcodes gives an instruction's RV32 encoding its own name when RV64 encodes it differently,
# e.g. slli_rv32 or rev8.rv32: both are written slli and rev8 in assembly
RV32_ENCODING_SUFFIX = re.compile(r"[._]rv32$")
EXTENSION_FILE_XLENS = {"rv": {32, 64}, "rv32": {32}, "rv64": {64}}

parser = argparse.ArgumentParser(description='Scrape the five-embeddev quick reference page and generate the riscv documentation')
parser.add_argument('-i', '--opcode-data', type=str, help='Input opcode data in YAML format.',
                    default=opcodes_yaml)
parser.add_argument('-s', '--supplement-data', type=str,
                    help='InstructionSets.com RISC-V data (CC0) in JSON format, used only for opcodes missing from the '
                         'opcode data. Pass "none" to disable.',
                    default=instructionsets_data)
parser.add_argument('-x', '--xlen', type=int, choices=(32, 64), default=64,
                    help='Base integer register width to document. 32 leaves out the instructions that exist only on '
                         'RV64. Default is 64, which documents every instruction.')
parser.add_argument('-r', '--riscv-opcodes', type=str,
                    help='riscv-opcodes (BSD-3-Clause) source tarball, or its extensions directory, which says which '
                         'base widths each instruction exists on. Read only when --xlen is 32.',
                    default=riscv_opcodes_data)
parser.add_argument('-o', '--outputpath', type=str,
                    help='Final path of the .ts file. Default is ./asm-docs-riscv<xlen>.ts')

def bold_keyword(text, keyword):
    for keywordr in (keyword.upper(), keyword.lower()):
        rer = re.compile(f"\\b{keywordr}\\b")
        text,_ = re.subn(rer,f"<b>{keywordr}</b>",text)
    return text

class operation:
    def __init__(self, yaml_record, yaml_data):
        opcode = yaml_record['opcode'][0].upper()
        # Remove "@" and "c." from opcode
        # These are

        self.opcode = opcode
        self.opcode_alias = None
        if 'opcode_alias' in yaml_record:
            self.opcode_alias = yaml_record['opcode_alias'].upper()
        self.base_opcodes = [line.split()[0].upper() for line in yaml_record.get('psuedo_to_base', []) if line.split()]

        tool_opcode_args = opcode + " " + ', '.join(yaml_record['opcode_args']) + "\n"
        html_opcode_args = f"<span class=\"opcode\"><b>{opcode}</b> {', '.join(yaml_record['opcode_args'])}</span>"

        # Upstream opcodes.yaml matches pseudoinstructions to manual text by keyword, which can attach
        # a section from an unrelated ISA extension (e.g. NEG expands to integer SUB, yet opcodes.yaml
        # assigns it main_desc='f' from the floating-point FSGNJ sign-injection paragraph). Discard
        # a pseudoinstruction's scraped description when its ISA disagrees with all of its base opcodes.
        opcodes = yaml_data.get('opcodes', {})
        base_descs = {
            opcodes[base.lower()]['main_desc']
            for base in self.base_opcodes
            if base.lower() in opcodes and 'main_desc' in opcodes[base.lower()]
        }
        mismatched_pseudo_desc = (
            yaml_record['opcode_group'] == 'psuedo'
            and 'main_desc' in yaml_record
            and bool(base_descs)
            and yaml_record['main_desc'] not in base_descs
        )

        # What ISA does this opcode belong to?
        # Is it a psuedo opcode?
        group=""

        if mismatched_pseudo_desc:
            if len(base_descs) == 1:
                group += next(iter(base_descs))
        elif 'main_desc' in yaml_record:
            group += yaml_record['main_desc']
        if 'psuedo' == yaml_record['opcode_group']:
            group += "(pseudo)" 

        html_code = ""
        text_code = ""
        html_group = f"<br><div><b>ISA</b>: {group}</div>"

        if 'psuedo_to_base' in yaml_record:
            html_code += "<br><div><b>Equivalent ASM:</b><pre>"
            html_code += "\n".join(yaml_record['psuedo_to_base'])
            html_code += "</pre></div>"
            text_code += "Equivalent ASM:\n\n" + "\n".join(yaml_record['psuedo_to_base'])
        
        if 'main_url_base' in yaml_record and not mismatched_pseudo_desc:
            main_url_base = yaml_record['main_url_base']
            main_desc = yaml_record['main_desc']
            main_id = yaml_record['main_id']

            opcode_descs = yaml_record['desc'][main_desc][main_id]['text']
            tool_desc = "\n".join(opcode_descs) + "\n\n" + text_code + "\n\n(ISA: " + group + ")"
            html_desc = "<br><div>" + "<br>".join([bold_keyword(x,opcode) for x in opcode_descs]) + "</div>"

                
            self.url = htmlhost + main_url_base + main_id
            self.tooltip = tool_desc
            # extract all elements under the second column and the third column which are td
            # and put them into a new div tag
            self.html = "<div>" + html_opcode_args + html_desc + html_code + html_group + "</div>"
        elif 'psuedo_to_base' in yaml_record:
            self.url = htmlhost
            self.tooltip = "Psuedo Instruction.\n\n" + text_code  + "\n\n"
            self.html = "<div>" + html_opcode_args +  html_code + html_group + "</div>"
        else:
            self.url = htmlhost
            self.tooltip = "\n\n(ISA: " + group + ")"
            self.html = "<div>" + html_opcode_args  + html_group + "</div>"
        
    def __str__(self):
        dic = {
            # no opcode here
            "tooltip": self.tooltip,
            "url": self.url,
            "html": self.html
        }
        return json.dumps(dic, indent=16, separators=(',', ': '), sort_keys=True)

def load_text(location):
    if location[:4] == "http":
        r = requests.get(location)
        r.raise_for_status()
        r.encoding = 'utf-8'
        return r.text
    with open(location, 'r') as fin:
        return fin.read()

def riscv_opcodes_extension_files(location):
    """Yield the name and text of each file of riscv-opcodes' ratified extensions"""
    if os.path.isdir(location):
        for name in sorted(os.listdir(location)):
            path = os.path.join(location, name)
            if os.path.isfile(path):
                with open(path) as fin:
                    yield name, fin.read()
        return
    if location[:4] == "http":
        r = requests.get(location)
        r.raise_for_status()
        archive = io.BytesIO(r.content)
    else:
        with open(location, 'rb') as fin:
            archive = io.BytesIO(fin.read())
    with tarfile.open(fileobj=archive, mode='r:gz') as tar:
        for member in tar.getmembers():
            # <repository>-<branch>/extensions/<file>: the unratified extensions are a directory below it
            parts = member.name.split('/')
            if member.isfile() and len(parts) == 3 and parts[1] == 'extensions':
                yield parts[2], tar.extractfile(member).read().decode('utf-8')

def instruction_xlens(location):
    """Map each instruction in riscv-opcodes to the base widths it exists on, from the rv_, rv32_ or rv64_ prefix of
    the extension files that define it or, with $pseudo_op, define it again with another encoding"""
    xlens = defaultdict(set)
    for name, text in riscv_opcodes_extension_files(location):
        widths = EXTENSION_FILE_XLENS.get(name.split('_')[0])
        if not widths:
            continue
        for line in text.splitlines():
            tokens = line.split()
            if not tokens or tokens[0].startswith('#') or tokens[0] == '$import':
                continue
            mnemonic = tokens[2] if tokens[0] == '$pseudo_op' else tokens[0]
            xlens[RV32_ENCODING_SUFFIX.sub('', mnemonic).upper()] |= widths
    if not xlens:
        raise ValueError(f"No instructions found in riscv-opcodes data at {location}")
    return xlens

def supplement_record(instruction):
    opcode = instruction['mnemonic'].upper()
    syntax = instruction['syntax'].strip()
    operands = syntax[len(opcode):].strip() if syntax.upper().startswith(opcode) else ""
    group = "pseudo" if instruction['extension'] == 'Pseudo' else instruction['extension']
    description = instruction['description'].strip()
    html_code = f'<span class="opcode"><b>{opcode}</b> {html.escape(operands)}</span>'
    html_desc = f"<br><div>{html.escape(description)}</div>"
    html_group = f"<br><div><b>ISA</b>: {html.escape(group)}</div>"
    return {
        "html": f"<div>{html_code}{html_desc}{html_group}</div>",
        "tooltip": f"{description}\n\n(ISA: {group})",
        "url": instructionsets_host + instruction['mnemonic'].lower().replace('.', '_') + "/",
    }

def supplement_opcodes(supplement_data, known_opcodes):
    for instruction in supplement_data['instructions']:
        opcode = instruction['mnemonic'].upper()
        extension = instruction['extension'].lower()
        if opcode in known_opcodes or opcode in SUPPLEMENT_SKIPPED_OPCODES:
            continue
        if any(marker in extension for marker in SUPPLEMENT_SKIPPED_EXTENSION_MARKERS):
            continue
        yield opcode, supplement_record(instruction)

if __name__ == '__main__':
    args = parser.parse_args()
    yaml_data=None
    try:
        yaml_data = yaml.safe_load(load_text(args.opcode_data))
    except (OSError, requests.RequestException, yaml.YAMLError) as exc:
        print("ERROR: Loading YAML file or URL: " + args.opcode_data + ":")
        print(exc)
        sys.exit(-1)

    rv64_only = set()
    if args.xlen == 32:
        rv64_only = {mnemonic for mnemonic, widths in instruction_xlens(args.riscv_opcodes).items() if widths == {64}}

    with open(args.outputpath or f'./asm-docs-riscv{args.xlen}.ts', "w") as output:
        
        output.write("""
import type {AssemblyInstructionInfo} from '../../../types/assembly-docs.interfaces.js';

export function getAsmOpcode(opcode: string | undefined): AssemblyInstructionInfo | undefined {
    if (!opcode) return;
    switch (opcode.toUpperCase()) {
""".lstrip())

        # Pseudoinstructions missing from the upstream YAML data
        extra_pseudos = [
            {
                "opcode": "SGT",
                "args": "rd, rs, rt",
                "equivalent": "slt rd, rt, rs",
            },
            {
                "opcode": "SGTU",
                "args": "rd, rs, rt",
                "equivalent": "sltu rd, rt, rs",
            },
        ]

        known_opcodes = {pseudo["opcode"] for pseudo in extra_pseudos}
        for record in [operation(o, yaml_data) for o in yaml_data['opcodes'].values()]:
            # for each opcode
            known_opcodes.add(record.opcode)
            if record.opcode_alias:
                known_opcodes.add(record.opcode_alias)
            # A pseudoinstruction is left out with the instructions it stands for, e.g. NEGW with SUBW
            if rv64_only.intersection([record.opcode, *record.base_opcodes]):
                continue
            output.write(f'        case "{record.opcode}":\n')
            if record.opcode_alias:
                output.write(f'        case "{record.opcode_alias}":\n')
            output.write(f'            return {str(record)[:-1]}            }};\n\n')

        # Opcodes missing from the upstream YAML data (newer extensions), from the InstructionSets.com data
        if args.supplement_data != "none":
            supplement_data = json.loads(load_text(args.supplement_data))
            for opcode, info in supplement_opcodes(supplement_data, known_opcodes):
                if opcode in rv64_only:
                    continue
                info_json = json.dumps(info, indent=16, separators=(',', ': '), sort_keys=True)
                output.write(f'        case "{opcode}":\n')
                output.write(f'            return {info_json[:-1]}            }};\n\n')

        for pseudo in extra_pseudos:
            op = pseudo["opcode"]
            operands = pseudo["args"]
            equiv = pseudo["equivalent"]
            html = (
                f'<div><span class="opcode"><b>{op}</b> {operands}</span>'
                f'<br><div><b>Equivalent ASM:</b><pre>{equiv}</pre></div>'
                f'<br><div><b>ISA</b>: (pseudo)</div></div>'
            )
            tooltip = f"Psuedo Instruction.\n\nEquivalent ASM:\n\n{equiv}\n\n"
            info = json.dumps({"html": html, "tooltip": tooltip, "url": htmlhost}, indent=16, separators=(',', ': '), sort_keys=True)
            output.write(f'        case "{op}":\n')
            output.write(f'            return {info[:-1]}            }};\n\n')

        output.write("""
    }
}
""")

