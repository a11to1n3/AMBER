# ambr viewer player

Source of the browser player that `ambr.animate` embeds in its HTML. The
package ships the built bundle `src/ambr/_viewer/player.js`; rebuild it
after changing `main.js`:

```bash
cd js/viewer
npm ci
npm run build
```

The bundle includes three.js (MIT license, `src/ambr/_viewer/LICENSE-three.txt`).
