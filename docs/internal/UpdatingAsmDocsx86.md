If you need to update the x86 asm documentation, run `etc/scripts/docenizers/docenizer-amd64.py`. The Makefile next to it
installs the Python packages the script needs (through `uv`), and writes the result to
`lib/asm-docs/generated/asm-docs-amd64.ts`:

```bash
cd etc/scripts/docenizers
make -W docenizer-amd64.py ../../../lib/asm-docs/generated/asm-docs-amd64.ts
```

You can use some options in the script:

- `-o`/`--outputpath` - Final destination of the generated TypeScript file
- `-i`/`--inputfolder` - Points to the downloaded and extracted .html files
- `-d`/`--downloadfolder` - Points to the download folder to use in case a new version is needed

Please report any problems you encounter
