const ICONS = {
  chat: (
    <>
      <path d="M20 11.8c0 4-3.7 7.2-8.3 7.2-1 0-2-.2-2.9-.5L4.5 20l1.2-3.6C4.6 15.1 4 13.5 4 11.8 4 7.8 7.7 4.6 12.3 4.6S20 7.8 20 11.8Z" />
      <path d="M8.5 11.7h7.2" />
    </>
  ),
  library: (
    <>
      <path d="M12 6.4C10.4 5.1 8.2 4.6 5 4.6v13c3.2 0 5.4.5 7 1.8 1.6-1.3 3.8-1.8 7-1.8v-13c-3.2 0-5.4.5-7 1.8Z" />
      <path d="M12 6.4v13" />
    </>
  ),
  search: (
    <>
      <circle cx="11" cy="11" r="6.2" />
      <path d="m15.7 15.7 4.3 4.3" />
    </>
  ),
  document: (
    <>
      <path d="M7 3.8h6.2L17.8 8v12.2H7z" />
      <path d="M13.2 3.8V8h4.6" />
      <path d="M9.4 12.2h5.2M9.4 15.2h5.2" />
    </>
  ),
  download: (
    <>
      <path d="M12 4.5v10.8" />
      <path d="m8.2 11.6 3.8 3.8 3.8-3.8" />
      <path d="M5.2 19.5h13.6" />
    </>
  ),
  edit: (
    <>
      <path d="M4.5 19.5h4l10.2-10.2-4-4L4.5 15.5z" />
      <path d="m12.8 7.2 4 4" />
    </>
  ),
  pause: (
    <>
      <path d="M9 6v12M15 6v12" />
    </>
  ),
  help: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M9.6 9.5a2.5 2.5 0 1 1 3.6 2.2c-.8.4-1.2.9-1.2 1.8" />
      <path d="M12 16.7h.01" />
    </>
  ),
  alert: (
    <>
      <path d="M12 4.2 20.3 19H3.7z" />
      <path d="M12 9.2v4.4" />
      <path d="M12 16.4h.01" />
    </>
  ),
  plus: <path d="M12 5v14M5 12h14" />,
  x: <path d="m6 6 12 12M18 6 6 18" />,
  trash: (
    <>
      <path d="M5 7h14" />
      <path d="M9 7V5h6v2" />
      <path d="m7.5 7 .7 11h7.6l.7-11" />
      <path d="M10.5 11v4M13.5 11v4" />
    </>
  ),
};

export default function Icon({ name, size = 18 }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {ICONS[name] || null}
    </svg>
  );
}
