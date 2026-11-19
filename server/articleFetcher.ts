import { lookup } from 'node:dns/promises';
import { request as httpRequest } from 'node:http';
import { request as httpsRequest } from 'node:https';
import { isIP } from 'node:net';
import { load } from 'cheerio';

const MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const MAX_ARTICLE_CHARACTERS = 100_000;
const MAX_REDIRECTS = 5;
const REQUEST_TIMEOUT_MS = 20_000;
const USER_AGENT =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 ' +
  '(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36';

export class ArticleFetchError extends Error {
  constructor(
    message: string,
    readonly statusCode: number
  ) {
    super(message);
    this.name = 'ArticleFetchError';
  }
}

interface FetchedArticle {
  title: string;
  text: string;
  url: string;
}

interface PublicAddress {
  address: string;
  family: number;
}

function isPublicIpv4(address: string): boolean {
  const octets = address.split('.').map(Number);
  if (
    octets.length !== 4 ||
    octets.some((octet) => !Number.isInteger(octet) || octet < 0 || octet > 255)
  ) {
    return false;
  }

  const [first, second, third] = octets;
  return !(
    first === 0 ||
    first === 10 ||
    first === 127 ||
    (first === 100 && second >= 64 && second <= 127) ||
    (first === 169 && second === 254) ||
    (first === 172 && second >= 16 && second <= 31) ||
    (first === 192 && second === 0 && third === 0) ||
    (first === 192 && second === 0 && third === 2) ||
    (first === 192 && second === 88 && third === 99) ||
    (first === 192 && second === 168) ||
    (first === 198 && (second === 18 || second === 19)) ||
    (first === 198 && second === 51 && third === 100) ||
    (first === 203 && second === 0 && third === 113) ||
    first >= 224
  );
}

function ipv6ToBigInt(address: string): bigint | null {
  if (address.includes('%')) return null;

  let value = address.toLowerCase();
  const embeddedIpv4 = value.match(/(\d{1,3}(?:\.\d{1,3}){3})$/);
  if (embeddedIpv4) {
    const octets = embeddedIpv4[1].split('.').map(Number);
    if (octets.some((octet) => octet < 0 || octet > 255)) return null;
    const high = ((octets[0] << 8) | octets[1]).toString(16);
    const low = ((octets[2] << 8) | octets[3]).toString(16);
    value = value.replace(embeddedIpv4[1], `${high}:${low}`);
  }

  const halves = value.split('::');
  if (halves.length > 2) return null;
  const left = halves[0] ? halves[0].split(':') : [];
  const right = halves.length === 2 && halves[1] ? halves[1].split(':') : [];
  const missing = 8 - left.length - right.length;
  if ((halves.length === 1 && missing !== 0) || (halves.length === 2 && missing < 1)) {
    return null;
  }

  const groups = [...left, ...Array(Math.max(missing, 0)).fill('0'), ...right];
  if (groups.length !== 8 || groups.some((part) => !/^[\da-f]{1,4}$/.test(part))) {
    return null;
  }

  return groups.reduce((result, part) => (result << 16n) | BigInt(`0x${part}`), 0n);
}

function isPublicIp(address: string): boolean {
  const family = isIP(address);
  if (family === 4) return isPublicIpv4(address);
  if (family !== 6) return false;

  const value = ipv6ToBigInt(address);
  if (value === null) return false;

  const firstGroup = Number(value >> 112n);
  const secondGroup = Number((value >> 96n) & 0xffffn);

  // Only globally routable unicast space; exclude special-use/documentation ranges.
  return (
    firstGroup >= 0x2000 &&
    firstGroup <= 0x3fff &&
    firstGroup !== 0x3fff &&
    !(firstGroup === 0x2001 && (secondGroup <= 0x01ff || secondGroup === 0x0db8)) &&
    firstGroup !== 0x2002
  );
}

async function resolvePublicHost(hostname: string): Promise<PublicAddress[]> {
  const bareHostname = hostname.replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
  if (
    !bareHostname ||
    bareHostname === 'localhost' ||
    bareHostname.endsWith('.localhost') ||
    bareHostname.endsWith('.local') ||
    bareHostname.endsWith('.internal')
  ) {
    throw new ArticleFetchError('Chỉ hỗ trợ liên kết website công khai.', 400);
  }

  const literalFamily = isIP(bareHostname);
  const addresses = literalFamily
    ? [{ address: bareHostname, family: literalFamily }]
    : await lookup(bareHostname, { all: true, verbatim: true }).catch(() => {
        throw new ArticleFetchError('Không phân giải được tên miền của liên kết.', 400);
      });

  if (!addresses.length || addresses.some(({ address }) => !isPublicIp(address))) {
    throw new ArticleFetchError('Liên kết trỏ tới địa chỉ mạng không được phép.', 400);
  }

  return addresses;
}

function requestPage(url: URL, addresses: PublicAddress[]): Promise<{ statusCode: number; location?: string; contentType?: string; html: string }> {
  const request = url.protocol === 'https:' ? httpsRequest : httpRequest;
  const pinnedAddress = addresses[0];

  return new Promise((resolve, reject) => {
    let settled = false;
    const finishWithError = (error: Error) => {
      if (settled) return;
      settled = true;
      reject(error);
    };

    const req = request(
      url,
      {
        method: 'GET',
        headers: {
          'User-Agent': USER_AGENT,
          Accept: 'text/html,application/xhtml+xml',
          'Accept-Encoding': 'identity',
          'Accept-Language': 'vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7',
          Referer: `${url.protocol}//${url.host}/`,
        },
        lookup: (_hostname, options, callback) => {
          if (options.all) {
            callback(null, addresses);
          } else {
            callback(null, pinnedAddress.address, pinnedAddress.family);
          }
        },
      },
      (response) => {
        const statusCode = response.statusCode ?? 502;
        const location = response.headers.location;
        const contentType = response.headers['content-type'];

        if (statusCode >= 300 && statusCode < 400 && location) {
          response.resume();
          if (settled) return;
          settled = true;
          resolve({ statusCode, location, contentType, html: '' });
          return;
        }

        if (statusCode < 200 || statusCode >= 300) {
          response.resume();
          finishWithError(new ArticleFetchError(`Website trả về mã lỗi ${statusCode}.`, 502));
          return;
        }

        if (!contentType?.toLowerCase().match(/text\/html|application\/xhtml\+xml/)) {
          response.resume();
          finishWithError(new ArticleFetchError('Liên kết không trả về nội dung trang HTML.', 415));
          return;
        }

        let html = '';
        let byteLength = 0;
        response.setEncoding('utf8');
        response.on('data', (chunk: string) => {
          byteLength += Buffer.byteLength(chunk, 'utf8');
          if (byteLength > MAX_RESPONSE_BYTES) {
            response.destroy();
            finishWithError(new ArticleFetchError('Trang bài viết vượt quá giới hạn 2 MB.', 413));
            return;
          }
          html += chunk;
        });
        response.on('end', () => {
          if (settled) return;
          settled = true;
          resolve({ statusCode, contentType, html });
        });
        response.on('error', finishWithError);
      }
    );

    req.setTimeout(REQUEST_TIMEOUT_MS, () => {
      req.destroy(new Error('timeout'));
    });
    req.on('error', (error) => {
      if (settled) return;
      finishWithError(
        error.message === 'timeout'
          ? new ArticleFetchError('Website phản hồi quá lâu, vui lòng thử lại.', 504)
          : new ArticleFetchError('Không thể tải nội dung từ website này.', 502)
      );
    });
    req.end();
  });
}

function cleanArticleText(html: string): { title: string; text: string } {
  const $ = load(html);
  const title =
    $('meta[property="og:title"]').attr('content')?.trim() ||
    $('meta[name="twitter:title"]').attr('content')?.trim() ||
    $('h1').first().text().trim() ||
    $('title').first().text().trim();

  let jsonLdText = '';
  $('script[type="application/ld+json"]').each((_index, element) => {
    try {
      const raw = $(element).html() ?? '';
      const parsed = JSON.parse(raw);
      const candidates = Array.isArray(parsed) ? parsed : [parsed, ...(parsed['@graph'] ?? [])];
      for (const item of candidates) {
        if (typeof item?.articleBody === 'string' && item.articleBody.trim().length > jsonLdText.length) {
          jsonLdText = item.articleBody.trim();
        }
      }
    } catch {
      // Some publishers emit malformed JSON-LD; fall back to the HTML article selectors.
    }
  });

  $('script, style, noscript, iframe, svg, nav, footer, aside, form, button, [role="navigation"], [aria-hidden="true"]').remove();
  $(
    '[class*="advert"], [id*="advert"], [class*="social"], [class*="related"], [class*="comment"], [class*="newsletter"], [class*="breadcrumb"]'
  ).remove();

  const candidates = $(
    [
      'article',
      'main',
      '[role="main"]',
      '.fck_detail',
      '.article-content',
      '.article-body',
      '[data-component="article-detail"]',
    ].join(', ')
  ).toArray();
  const bestCandidate = candidates
    .map((element) => {
      const paragraphs = $(element)
        .find('p')
        .toArray()
        .map((paragraph) => $(paragraph).text().replace(/\s+/g, ' ').trim())
        .filter((paragraph) => paragraph.length >= 35);
      return { paragraphs, score: paragraphs.reduce((sum, paragraph) => sum + paragraph.length, 0) };
    })
    .sort((a, b) => b.score - a.score)[0];

  let paragraphs = bestCandidate?.paragraphs ?? [];
  if (paragraphs.length === 0) {
    paragraphs = $('p')
      .toArray()
      .map((paragraph) => $(paragraph).text().replace(/\s+/g, ' ').trim())
      .filter((paragraph) => paragraph.length >= 35);
  }

  let text = jsonLdText || paragraphs.join('\n\n');
  if (text.length < 120) {
    const container = candidates[0] ?? $('body').get(0);
    text = container
      ? $(container)
          .text()
          .replace(/\s+/g, ' ')
          .trim()
      : '';
  }

  if (title && !text.toLocaleLowerCase().startsWith(title.toLocaleLowerCase())) {
    text = `${title}\n\n${text}`;
  }

  return { title, text: text.slice(0, MAX_ARTICLE_CHARACTERS).trim() };
}

export async function fetchArticle(input: string): Promise<FetchedArticle> {
  if (typeof input !== 'string' || input.length > 2048) {
    throw new ArticleFetchError('Liên kết không hợp lệ hoặc quá dài.', 400);
  }

  let currentUrl: URL;
  try {
    currentUrl = new URL(input.trim());
  } catch {
    throw new ArticleFetchError('Vui lòng nhập một liên kết URL hợp lệ.', 400);
  }

  if (!['http:', 'https:'].includes(currentUrl.protocol) || currentUrl.username || currentUrl.password) {
    throw new ArticleFetchError('Chỉ hỗ trợ liên kết HTTP hoặc HTTPS công khai.', 400);
  }

  const candidateUrls: URL[] = [currentUrl];
  if (currentUrl.hostname === 'vnexpress.net' || currentUrl.hostname.endsWith('.vnexpress.net')) {
    const ampUrl = new URL(currentUrl);
    ampUrl.hostname = 'vnexpress.net';
    ampUrl.searchParams.set('output', '1');
    candidateUrls.push(ampUrl);
  }

  let lastError: ArticleFetchError | null = null;
  for (const candidateUrl of candidateUrls) {
    currentUrl = candidateUrl;
    try {
      return await fetchArticleCandidate(currentUrl);
    } catch (error) {
      if (!(error instanceof ArticleFetchError)) throw error;
      lastError = error;
      if (![502, 504, 422].includes(error.statusCode)) throw error;
    }
  }

  throw lastError ?? new ArticleFetchError('Không thể tải nội dung bài viết.', 502);
}

async function fetchArticleCandidate(initialUrl: URL): Promise<FetchedArticle> {
  let currentUrl = initialUrl;
  for (let redirect = 0; redirect <= MAX_REDIRECTS; redirect += 1) {
    const addresses = await resolvePublicHost(currentUrl.hostname);
    let page: Awaited<ReturnType<typeof requestPage>> | null = null;
    let lastRequestError: ArticleFetchError | null = null;
    for (const address of addresses) {
      try {
        page = await requestPage(currentUrl, addresses.filter((item) => item.address === address.address));
        break;
      } catch (error) {
        if (error instanceof ArticleFetchError) {
          lastRequestError = error;
          continue;
        }
        throw error;
      }
    }
    if (!page) throw lastRequestError ?? new ArticleFetchError('Không thể tải nội dung từ website này.', 502);

    if (page.location) {
      if (redirect === MAX_REDIRECTS) {
        throw new ArticleFetchError('Website chuyển hướng quá nhiều lần.', 502);
      }
      try {
        currentUrl = new URL(page.location, currentUrl);
      } catch {
        throw new ArticleFetchError('Website chuyển hướng tới một liên kết không hợp lệ.', 502);
      }
      if (!['http:', 'https:'].includes(currentUrl.protocol) || currentUrl.username || currentUrl.password) {
        throw new ArticleFetchError('Website chuyển hướng tới một liên kết không được phép.', 400);
      }
      continue;
    }

    const article = cleanArticleText(page.html);
    if (article.text.length < 80) {
      throw new ArticleFetchError('Không tìm thấy nội dung bài viết có thể trích xuất trên trang này.', 422);
    }

    return { ...article, url: currentUrl.toString() };
  }

  throw new ArticleFetchError('Không thể tải nội dung bài viết.', 502);
}
