import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

// Only posts written for this blog belong here. External articles and talks go in ABOUT.talks.
const blog = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/blog' }),
  schema: z.object({
    title: z.string(),
    subtitle: z.string().optional(),
    date: z.string(),
    categories: z.string().optional(),
    tags: z.array(z.string()).optional(),
    layout: z.string().optional(),
  }),
});

export const collections = { blog };
