import type { Corpus, Doc, Example } from "../types";

const ROWS = ["Revenue", "Gross margin", "Operating income", "Net income", "Total assets"];

interface Props { corpus: Corpus; disabled: boolean; onAsk: (question: string) => void }

/** Headline figures side by side. A figure read from a table opens at once; a gap asks the model. */
export default function Overview({ corpus, disabled, onAsk }: Props) {
  const figures = (corpus.examples ?? []).filter((e): e is Example & { value: number } => typeof e.value === "number");
  const companies = corpus.documents.filter((d): d is Doc & { company: string } => figures.some((f) => f.company === d.company));
  if (!companies.length) return null;

  return (
    <section className="overview" aria-labelledby="overview-title">
      <h3 id="overview-title">Headline figures <span>US$ billions, latest fiscal year</span></h3>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <td />
              {companies.map((d) => <th key={d.document_id} scope="col">{d.company}<span>FY{d.year}</span></th>)}
            </tr>
          </thead>
          <tbody>
            {ROWS.map((row) => {
              const largest = Math.max(...figures.filter((f) => f.row === row).map((f) => Math.abs(f.value)), 1);
              return (
                <tr key={row}>
                  <th scope="row">{row}</th>
                  {companies.map((d) => {
                    const figure = figures.find((f) => f.row === row && f.company === d.company);
                    const question = figure?.question ?? `What was ${d.company} ${row.toLowerCase()} in ${d.year}?`;
                    return (
                      <td key={d.document_id}>
                        <button disabled={disabled} title={question} aria-label={question} onClick={() => onAsk(question)}>
                          {figure ? (
                            <>
                              <b>{(figure.value / 1e9).toFixed(1)}</b>
                              <svg viewBox="0 0 100 4" preserveAspectRatio="none" aria-hidden="true">
                                <rect width={(Math.abs(figure.value) / largest) * 100} height="4" />
                              </svg>
                            </>
                          ) : (
                            <i>ask</i>
                          )}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="note">Select a figure to see it on the page it was printed on.</p>
    </section>
  );
}
