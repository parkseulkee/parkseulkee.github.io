import { defineConfig } from "astro/config";
import tailwind from "@astrojs/tailwind";
import mdx from "@astrojs/mdx";
import sitemap from "@astrojs/sitemap";
import react from "@astrojs/react";

export default defineConfig({
  site: "https://parkseulkee.github.io",
  integrations: [react(), tailwind(), mdx(), sitemap({ filter: (url) => !url.endsWith("/work/data-pipeline/") })],
  markdown: {
    shikiConfig: {
      theme: "github-dark",
    },
  },
});
