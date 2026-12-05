# Release steps (GitHub + Zenodo)

1. On github.com, create a new **empty** repository (no README, no license, no .gitignore).
2. In PowerShell, inside this folder, run `.\push_to_github.ps1 -RepoUrl https://github.com/<user>/<repo>.git`.
   The script checks the files (no file over 50 MB, no images, no credential files, no Windows user name),
   shows the file count and size and asks Y/N before it pushes.
3. Go to zenodo.org and choose **Log in with GitHub**.
4. In Zenodo, open the GitHub settings (account menu → GitHub) and switch the repository **on**.
5. On GitHub, make the repository **public** (Settings → General → Danger Zone → Change visibility).
6. On GitHub, go to Releases → Draft a new release → tag `v1.0.0` → title `v1.0.0` → **Publish release**.
   (The article DOI is added to the Zenodo record and README after publication.)
7. Open the new Zenodo record, copy the **concept DOI** (the "all versions" DOI, shown under "Cite all versions")
   and send it to the co-authors for the Data and code availability statement of the paper. Then put it into
   `CITATION.cff` (`doi:`) and README.md.
