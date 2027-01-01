'use client';

const SAMPLES = [
  '这个研究方向近年的主要进展是什么？',
  '有哪些文献讨论了这一机制？',
  '这些研究主要使用了哪些数据与方法？',
  '目前存在哪些主要争议与局限？',
];

export default function EmptyState({ onPick }) {
  return (
    <div className="empty-chat">
      <div className="empty-mark">R</div>
      <h1>从一个需要文献依据的问题开始</h1>
      <p>
        回答只依据本地论文库切片，并带作者、年份、页码；检索走
        「向量 + 词法 + 子句」多路召回。
      </p>
      <div className="samples">
        {SAMPLES.map((sample) => (
          <button
            type="button"
            className="sample"
            key={sample}
            onClick={() => onPick(sample)}
          >
            {sample}
          </button>
        ))}
      </div>
    </div>
  );
}
