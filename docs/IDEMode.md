# IDE Mode (Tree View)

The "IDE Mode", also known as the "Tree View" allows you to work with multiple files.

## Features

- **File Explorer:** The Tree View displays your project's files in a hierarchical structure, similar to a traditional IDE.
- **File Operations:** You can perform various file operations directly from the Tree View:
    - **Add new files:** Create new source files.
    - **Rename files:** Change the names of existing files.
    - **Delete files:** Remove files from your project.
    - **Include/exclude files from the build:** Choose which files to include in a compilation.
- **Project Management:**
    - **Save and Load:** Save your entire project, including all files and settings, as a `.zip` archive. You can later load this `.zip` file to restore your project.
    - **Build Systems:** The Tree View can build a project with CMake, Cargo, Maven or Make. Choose one from the build system dropdown and provide custom arguments for your build. Note that you will need the build system's manifest (`CMakeLists.txt`, `Cargo.toml`, `pom.xml` or `Makefile`) in your project for this to work. The dropdown only offers the build systems that support the selected language.
- **Drag and Drop:** You can drag and drop files from your computer directly into the Tree View to add them to your project.
- **Language Support:** The Tree View is language-aware and allows you to select the primary language for your project.

## Ctrl+S Behaviour

When a Tree View is active, pressing **Ctrl+S** (or **Cmd+S** on macOS) in any editor will include that editor's file in the tree and refresh it. If the file has not yet been named, a dialog will appear prompting you to enter a filename before it is included. This is controlled by the **"Make Ctrl+S include and save the file to a Tree if that's added to the UI"** setting, which is enabled by default.

If the setting is disabled, or if there is no active Tree View, Ctrl+S falls back to the behaviour configured in the general **"Ctrl+S"** setting:

- **Ask me** (default) — asks which of the actions below to use the first time, and remembers the answer.
- **Save To Local File** — downloads the editor content as a file.
- **Create Short Link** — generates and copies a short link.
- **Reformat code** — runs the code formatter.
- **Do nothing** — ignores the keypress.
- **Compile** — compiles the code.

## Tab Behaviour

When a Tree View is active, opening files from the tree will add their editors as tabs in the same editor panel rather than creating separate panels. Clicking a file that is already open will switch to its existing tab instead of opening a duplicate. New panes added from the top menu (such as editors or diff views) are also stacked into the editor area rather than being placed at the root of the layout.

## Adding Compilers and Executors

> **Important:** In IDE mode, compilers and executors must be added from the Tree View panel using the **"Compiler"** and **"Execution only"** entries in its **"Add new..."** menu. Do **not** add compilers from an individual source editor's dropdown — those are not associated with the tree and will not participate in multi-file builds. Only compilers and executors that belong to the tree can see all the files managed by it.

## How to Access

You can open the Tree View by clicking on the "Add..." button in the top menu and selecting "Tree (IDE Mode)".

## Closing and Reopening

Closing the Tree View keeps its project for the rest of the session: opening it again from the "Add..." menu brings back its files and settings as they were, including what was typed into files whose editors were closed in the meantime. Its compilers and executors close with it and are not brought back.

Until it is reopened, the project is not part of the page's state: shared links leave out the files that are not open in an editor, and reloading the page loses them. So when closing it would leave any of its files without an editor, the Tree View asks for confirmation first.

## Implementation Details

The core logic for the Tree View is implemented in the `static/panes/tree.ts` file. This file handles the UI, file operations, and communication with other parts of Compiler Explorer, such as the editors and compilers. The UI template for the tree view is in `views/templates/panes/tree.pug`.
