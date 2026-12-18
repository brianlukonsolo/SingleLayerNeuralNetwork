# GitHub Pages

**[Open the project page](https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/)**

## Publishing

GitHub Pages publishes `main` → `/docs`. Push a tested change to `main` to trigger the built-in Pages deployment. No custom build workflow or provider credentials are required.

All featured projects follow `https://brianlukonsolo.github.io/<exact-repository-name>/`. This preserves existing repository names and the neural-network site’s established address.

## Scope

The existing book, live network playground, HTML, styles, JavaScript and media were preserved. The current site is carried unchanged to main; its public URL stays the same.

Application source files were not modified for this publishing change. Existing local work in other checkouts was kept separate.

## Verification

The landing page was checked at 1440px and 390px widths for layout overflow, failed assets and browser exceptions. New previews were exercised using their main controls. The five new landing pages passed automated axe WCAG A/AA checks. The existing neural-network page retains its prior styling; a contrast warning in its blue chapter labels is pre-existing and was not introduced by this change.

Browser-only previews are labelled in the interface. Full application setup and test commands remain in the repository README.
