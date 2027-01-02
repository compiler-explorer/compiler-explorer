# Adding a new formatter

- Add a `etc/config/compiler-explorer.local.properties` file (for details on the configuration system, see [Configuration.md](Configuration.md))

  - Add a new formatter under the `formatters` key
  - The new formatter can have the following keys: name, exe, styles, type, explicitVersion (to override version
    parsing), version (argument to get version info), versionRe (regex to filter out the right version info)
  - A style listed in `styles` can be backed by a style file on the server with `styleFile.<style>`. For example,
    `formatter.clangformat.styles=MyCorp:Google:LLVM` and
    `formatter.clangformat.styleFile.MyCorp=/path/to/.clang-format` runs clang-format with
    `--style=file:/path/to/.clang-format` when `MyCorp` is selected. The site's style settings take the clangformat
    formatter's `styles` list, and its first style is the default for new users.
  - Add a `lib/formatters/<formatter>.ts` file using the template below, replacing `Type` and `type` as appropriate

    ```js
    import {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
    import {BaseFormatter} from './base.js';
    import {FormatOptions} from './base.interfaces.js';

    export class TypeFormatter extends BaseFormatter {
      static get key() {
        return 'type';
      }
    }
    ```

  - The value returned by `key` above corresponds to the `type` property you set in the compiler-explorer properties
    configuration file.
  - Tweak `format(source: string, options: FormatOptions): Promise<UnprocessedExecResult>` and
    `isValidStyle(style: string): boolean` as necessary. See the JSDoc for `format` and the implementations for other
    formatters to get a further understanding of how to implement `format(source, options)`.

- Add your `TypeFormatter` to `lib/formatters/_all.ts` in alphabetical order

- Set `formatter` to the new formatter's id (its entry in the `formatters` property, not its `type`) for each language it
  formats in `lib/languages.ts`, and add a `register` call for each language's Monaco mode at the end of
  `static/formatter-registry.ts`

- You can check the output of http://localhost:10240/api/formats to be sure your formatter is there.

- Make an installer in the [infra](https://github.com/compiler-explorer/infra) repository. An example patch for adding
  an installer can be found [here](https://github.com/compiler-explorer/infra/pull/560)
