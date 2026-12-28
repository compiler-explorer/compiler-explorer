import {execSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import path from 'node:path';
import pug from 'pug';

// If you edit either cookies.pug or privacy.pug be aware this will trigger a popup on the users' next visit.
// Knowing the last versions here helps us be aware when this happens. If you get an error here and you _haven't_
// knowingly edited either policy, contact the CE team. If you have edited the cookies and know that this expected,
// just update the hash here.
const expectedHashes = {
    cookies: '08712179739d3679',
    privacy: '8db8fbc3b611581f',
};

function _execGit(command) {
    const gitResult = execSync(command);
    if (!gitResult) {
        throw new Error(`Failed to execute ${command}`);
    }
    return gitResult.toString();
}

export default function (content) {
    const filePath = this.resourcePath;
    const filename = path.basename(filePath, '.pug');
    const options = this.getOptions();
    if (!options.useGit) {
        this.emitWarning(new Error(`Running without git: file contents for ${filePath} will be wrong`));
    }
    const execGit = options.useGit ? _execGit : () => 'no-git-available';
    const lastTime = execGit(`git log -1 --format=%cd "${filePath}"`).trimEnd();
    const lastCommit = execGit(`git log -1 --format=%h "${filePath}"`).trimEnd();
    const gitChanges = execGit('git log --date=local --after="3 months ago" "--grep=(#[0-9]*)" --oneline')
        .split('\n')
        .map(line => line.match(/(?<hash>\w+) (?<description>.*)/))
        .filter(x => x)
        .map(match => match.groups);

    const compiled = pug.compile(content.toString(), {filename: filePath});

    // When calculating the hash we ignore the hard-to-predict values like lastTime and lastCommit, else every time
    // we merge changes in policies to main we get a new hash after checking in, and that breaks the build.
    const htmlTextForHash = compiled({gitChanges, lastTime: 'some-last-time', lastCommit: 'some-last-commit'});
    const hashDigest = createHash('sha256').update(htmlTextForHash).digest('hex').slice(0, 16);
    const expectedHash = expectedHashes[filename];
    if (options.useGit && expectedHash !== undefined && expectedHash !== hashDigest) {
        this.emitError(
            new Error(
                `Hash for file '${filePath}' changed from '${expectedHash}' to '${hashDigest}'` +
                    ` - if expected, update the definition in parsed_pug.js`,
            ),
        );
    }

    const htmlText = compiled({gitChanges, lastTime, lastCommit});
    const result = {
        hash: hashDigest,
        text: htmlText,
    };
    return `export default ${JSON.stringify(result)};`;
};
