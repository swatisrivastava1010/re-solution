# Security

Re:Solution runs on your own computer. Nothing is uploaded unless you choose a cloud service, and by default it only listens to the computer it runs on (`127.0.0.1`). The parts where security matters most:

- **Share on Wi-Fi:** a second listener for other devices on your home network, with an optional guest password and limits on wrong guesses.
- **Cloud keys:** kept in the system keychain (macOS Keychain or Windows Credential Manager), never in the app's folder.
- **Downloads:** every model file is checked against a known SHA-256 hash before it's used.

## Reporting a problem

Please report security problems privately, not in a public issue: use **Report a vulnerability** on the repository's [Security tab](https://github.com/swatisrivastava1010/re-solution/security). Say what you found, how to see it happen, and which version you used (shown in the About tab). You'll get a reply as soon as possible, and credit in the release notes if you'd like.

## Supported versions

Fixes go into the latest release on `main`. Updating is the same one-line command you installed with.
