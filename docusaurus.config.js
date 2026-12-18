// @ts-check

const fs = require('fs');
const path = require('path');

// Hybridizer Python's pages are not in this repository: they live beside its
// code, in hybridizer-io/hybridizer-python (docs/site), and are built from its
// newest release tag, put in python-docs/ by scripts/fetch-python-docs.sh.
// PYTHON_DOCS_PATH points at a checkout's docs/site instead, to write pages.
const pythonDocs = path.resolve(__dirname, process.env.PYTHON_DOCS_PATH || 'python-docs');
if (!fs.existsSync(pythonDocs)) {
  throw new Error(
    `No Hybridizer Python pages in ${pythonDocs}: run scripts/fetch-python-docs.sh, ` +
    'or set PYTHON_DOCS_PATH to the docs/site of a hybridizer-python checkout.');
}

const config = {
  title: 'Hybridizer Documentation',
  tagline: 'Performance everywhere, same code.',
  favicon: 'img/favicon.png',

  url: 'https://docs.hybridizer.io',
  baseUrl: '/',

  organizationName: 'hybridizer',
  projectName: 'hybridizer-docs',

  onBrokenLinks: 'throw',
  onBrokenMarkdownLinks: 'warn',

  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },
  markdown: {
    mermaid: true,
  },
  themes: ['@docusaurus/theme-mermaid'],
  plugins: [
    [
      '@docusaurus/plugin-content-docs',
      /** @type {import('@docusaurus/plugin-content-docs').Options} */ ({
        id: 'python',
        path: pythonDocs,
        routeBasePath: 'python',
        // The sidebar follows each page's sidebar_position, set in that repository.
        editUrl: ({docPath}) =>
          `https://github.com/hybridizer-io/hybridizer-python/edit/main/docs/site/${docPath}`,
      }),
    ],
  ],
  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */ ({
        docs: {
          sidebarPath: require.resolve('./sidebars.js'),
          editUrl: 'https://github.com/hybridizer-io/hybridizer-io.github.io/edit/master/',
          routeBasePath: '/'
        },
        blog: false,
        theme: {
          customCss: require.resolve('./src/css/custom.css'),
        },
      }),
    ],
  ],

  themeConfig: /** @type {import('@docusaurus/preset-classic').ThemeConfig} */ ({
    navbar: {

      logo: {
        alt: 'Hybridizer Logo',
        src: 'img/logo.svg',
        href: 'https://hybridizer.io'
      },
      items: [
        { type: 'docSidebar', sidebarId: 'docsSidebar', label: 'C#', position: 'left' },
        { type: 'doc', docsPluginId: 'python', docId: 'overview', label: 'Python', position: 'left' },
        { href: 'https://docs.altimesh.com', label: ' Docs', position: 'right' }
      ],
    },
    footer: {
      style: 'dark',
      links: [
      ],
      copyright: `Copyright © ${new Date().getFullYear()} Hybridizer. Built with Love in Paris.`,
    },
    prism: {
      theme: require('prism-react-renderer').themes.github,
      darkTheme: require('prism-react-renderer').themes.dracula,
      additionalLanguages: ['csharp']
    },
  }),
};

module.exports = config;
