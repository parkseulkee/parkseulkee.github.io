export const joined = { year: 2017, month: 9 };

export function careerDuration(date = new Date()) {
  const parts = new Intl.DateTimeFormat('en-US', {
    year: 'numeric', month: 'numeric', timeZone: 'Asia/Seoul',
  }).formatToParts(date);
  const year = Number(parts.find(part => part.type === 'year')?.value);
  const month = Number(parts.find(part => part.type === 'month')?.value);
  const total = (year - joined.year) * 12 + month - joined.month;
  const years = Math.floor(total / 12);
  const months = total % 12;
  return years + '년' + (months ? ' ' + months + '개월' : '');
}
