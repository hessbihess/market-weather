MARKET WEATHER — publish as a real website + phone app
=======================================================

This folder is a ready-to-upload GitHub repository. Once set up (about 10
minutes, all free), you get:

  * a public website at  https://YOUR-USERNAME.github.io/market-weather/
  * data refreshed AUTOMATICALLY every weekday after US market close
    (GitHub's servers run the Python script for you — your PC can stay off)
  * an installable app on Android and iPhone (no app store needed)

------------------------------------------------------------------
STEP 1 — Put it on GitHub (one time)
------------------------------------------------------------------
1. Create a free account at github.com (if you don't have one).
2. Click "+" (top right) -> "New repository".
   Name it:  market-weather   -> keep "Public" -> Create repository.
3. On the new repo page click "uploading an existing file".
   Drag EVERYTHING inside this folder into the upload box —
   including the hidden ".github" folder (if drag-drop misses it, use
   "Add file -> Upload files" and drag the .github folder itself).
   Click "Commit changes".

------------------------------------------------------------------
STEP 2 — Turn on the website
------------------------------------------------------------------
4. In the repo: Settings -> Pages -> under "Build and deployment",
   set Source to "GitHub Actions".
5. Go to the "Actions" tab -> enable workflows if asked ->
   click "Refresh & publish Market Weather" -> "Run workflow".
6. Wait ~3 minutes. Your site is live at:
   https://YOUR-USERNAME.github.io/market-weather/

From now on it refreshes itself every weekday at 6:30pm New York time.
(You can also press "Run workflow" any time for an instant refresh.)

------------------------------------------------------------------
STEP 3 — Install as an app on your phone
------------------------------------------------------------------
ANDROID: open the site in Chrome -> tap the three-dot menu ->
         "Add to Home screen" / "Install app". Done — it opens
         full-screen with its own icon, like any app.

IPHONE/IPAD: open the site in Safari -> tap the Share button ->
         "Add to Home Screen". Done.

This is called a PWA (progressive web app). It's free, updates itself,
and needs no app store approval.

------------------------------------------------------------------
Want it in the actual App Store / Play Store later?
------------------------------------------------------------------
The same code can be wrapped with a tool called Capacitor into store
apps. Costs: Google Play $25 one-time, Apple $99/year + requires a Mac
to build. Worth doing only when you have real users — the home-screen
install above gives 95% of the experience for free.

------------------------------------------------------------------
Files in this folder
------------------------------------------------------------------
refresh_local.py      fetches prices + rebuilds the page (GitHub runs it)
site_gen.py, dsp.py   the analysis engine
site_template.html    the website design
requirements.txt      Python libraries list
pwa/                  app icons + manifest + offline support
.github/workflows/    the automatic daily refresh schedule

Reminder: educational tool, not financial advice.
