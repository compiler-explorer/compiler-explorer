# Adding a new language

If you want to add a new language to the site, you should follow these steps:

- Add the new language to the `definitions` object in `lib/languages.ts`:

  - The syntax is as follows:

  ```js
  'language-key': {
    name: YOUR_LANGUAGE_DISPLAY_NAME,
    monaco: MONACO_MODE_ID,
    extensions: ARRAY_OF_FILE_EXTENSIONS_OF_YOUR_LANGUAGE,
    alias: [], // Leave empty unless needed,
    logoFilename: NAME_OF_LOGO_FILE, // Name of the logo file in public/logos/, or null
    logoFilenameDark: NAME_OF_DARK_LOGO_FILE, // The dark version of the logo, or null if there isn't one
    formatter: FORMATTER_KEY, // Key of the code formatter to use, or null
    previewFilter: null, // Regex of the source lines to leave out of a shared link's description, or null
    monacoDisassembly: null, // Monaco mode for the compiler's output if it isn't assembly, or null
  }
  ```

  - If the language is supported by Monaco Editor (You can find the list
    [here](https://github.com/microsoft/monaco-editor/tree/main/src/languages/definitions)), import its
    `monaco-editor/languages/definitions/{folder}/register` module in `static/monaco-setup.ts`, in alphabetical order.
    Set `monaco` to the `id` that the module registers, which can differ from the folder name: `solidity` registers `sol`
  - If not, you should implement your own language mode in `static/modes/{mode-id}-mode.ts`, where `{mode-id}` is the
    value of `monaco` above. In it, call `defineMonarchMode({id: '{mode-id}', tokens, configuration})` from
    `static/modes/mode-trait.ts`, with the id written out in the call, because a test looks for it there. See
    `static/modes/zig-mode.ts` for example tokens and configuration; the older modes like it register themselves
    directly instead. The file is found by its name and loaded when an editor first uses the language, so there's
    nothing to import
  - `language-key` is how your language will be referred internally by the code. In the rest of this document, replace
    `{language-key}` by the corresponding value in the real files
  - Add a logo file to the `public/logos/` folder and add its filename to the `logoFilename{Dark}` key(s) in the
    language object

- Add `{language-key}` to type list in `types/languages.interfaces.ts`
- Add the source code a new editor starts with as `examples/{language-key}/default{extension}`, where `{extension}` is the
  first entry in `extensions`
- Add a `lib/compilers/{language-key}.ts` file using the template below:

  ```js
  import {BaseCompiler} from '../base-compiler.js';

  export class LanguageCompiler extends BaseCompiler {
    static get key() {
      return 'language';
    }
  }
  ```

  - The value returned by `key` above corresponds to the `compilerType` value in
    `etc/config/{language-key}.defaults.properties` (Explained below). This is usually `{language-key}`, but you can use
    whatever fits best
  - Override the `optionsForFilter` method from the base class
  - Set `delayCleanupTemp=true` and `tempDirCleanupSecs=86400` (a day) in `etc/config/compiler-explorer.local.properties`,
    so the latest CE compile attempts remain on disk for you to review
  - For reference, the basic behaviour of BaseCompiler is:
    - make a random temporary folder
    - save example.extension to the new folder, the full path to this is the `inputFilename`
    - the `outputFilename` is determined by the `getOutputFilename()` method
    - execute the compiler.exe with the arguments from `optionsForFilter()` and adding `inputFilename`
    - be aware that the language class is only instanced once, so storing state is not possible
  - If the compiler has problems with the defaults, you will have to override the `runCompiler()` method too. When
    overriding it, here are some ideas:
    - set `execOptions.customCwd` parameter if the working directory needs to be somewhere else
    - set `execOptions.env` parameter if the compiler requires special environment variables
    - manipulate `options`, but make sure the user can still add their own arguments in CE
  - Compilations are cached under the request as it arrived plus the compiler's id, and ce-router computes the same key
    without knowing anything about your class. So adapt the request in the hooks that run after the key is built:
    `getDefaultFilters()`, `fixFiltersForCompiler()`, `fixBackendOptionsForCompiler()`, `optionsForFilter()`. Don't
    override `compile()` to change its arguments before calling `super.compile()`, and don't override `getCacheKey()`.

- Add your `LanguageCompiler` to `lib/compilers/_all.ts`, in alphabetical order

- Add a `etc/config/{language-key}.local.properties` file:

  - For the general configuration system details, refer to [Configuration.md](Configuration.md)
  - The specific configuration syntax for compilers is documented in [AddingACompiler.md](AddingACompiler.md)
  - This file is ignored by Git, so that you can test the config locally
  - You should add 1 compiler for the language you want to test
  - Test the command line options of the language compilers outside CE

- Add a new file `etc/config/{language-key}.defaults.properties`. This is where a default configuration will live

  - Usually, this loads default compilers from their usual paths on a normal installation (Check
    `etc/config/c++.defaults.properties` for an example)

- Of important note, for both files, is to properly define `compilerType` property in the newly added compilers. This
  should equal the value returned by your `LanguageCompiler.key` function

- Running `make dev EXTRA_ARGS="--debug --language {language-key}"` to tell CE to only load your new language

- You can check http://127.0.0.1:10240/api/compilers to be sure your language and compilers are there

- Make an installer in the [infra](https://github.com/compiler-explorer/infra) repository

- Add your language files (`{language-key}.*.properties` and `lib/compilers/{language-key}.ts`) to the list in
  `.github/labeler.yml`
