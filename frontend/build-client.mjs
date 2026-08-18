import { esbuildProjection } from "@microsoft/webui/projection.js";
import * as esbuild from "esbuild";

await esbuild.build({
  entryPoints: ["frontend/src/index.ts"],
  outfile: "frontend/dist/index.js",
  bundle: true,
  format: "esm",
  target: "es2022",
  tsconfig: "tsconfig.json",
  minify: true,
  sourcemap: false,
  metafile: true,
  plugins: [
    esbuildProjection({
      manifest: "frontend/dist/webui-projection.json",
    }),
  ],
});
