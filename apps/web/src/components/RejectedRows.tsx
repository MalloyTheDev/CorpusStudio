import type { RejectedRow } from "../platform/dataStudio";

const countRows = (n: number): string => (n === 1 ? "1 row" : `${n} rows`);

/** What a commit did not save, and why. `rows` holds the rejected rows in the order they now have in
 *  the editor, or null when the engine did not say which rows they were. */
export function RejectedRows({
  committed,
  skipped,
  rows,
}: {
  committed: number;
  skipped: number;
  rows: RejectedRow[] | null;
}) {
  const saved = committed > 0 ? `Committed ${countRows(committed)}.` : "No rows were committed.";
  const notSaved = `${countRows(skipped)} ${skipped === 1 ? "was" : "were"} not saved`;
  const left = `${skipped === 1 ? "was" : "were"} left in the editor`;
  // Only the sentence is announced, not a list that can run to thousands of rows.
  const role = committed > 0 ? "status" : "alert";

  return (
    <div className="cs-rejected">
      {rows ? (
        <>
          <p role={role}>
            {saved} {notSaved} and {left}:
          </p>
          <ul className="cs-rejected-list" tabIndex={0} aria-label="Rows that were not saved">
            {rows.map((row, i) => (
              <li key={i}>
                row {i + 1}: {row.issues.join("; ")}
              </li>
            ))}
          </ul>
        </>
      ) : committed > 0 ? (
        <p role={role}>
          {saved} {notSaved}, but the engine did not say which, so all of your text was left in the
          editor. Remove the rows that were saved before you commit again, or they will be added
          twice.
        </p>
      ) : (
        <p role={role}>
          {saved} {notSaved} and {left}. Use Preview to see why.
        </p>
      )}
    </div>
  );
}
