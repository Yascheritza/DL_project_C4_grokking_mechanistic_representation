"""Render the timed defense outline and archived plots as a slide PDF."""
from pathlib import Path
import argparse
from .archive_results import activation_comparison
import csv
from .build_report import out, src
from .pdf_layout import ink, muted, teal, paragraph, Canvas, colors


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--extra",type=Path,default=Path("report/results/incoming"))
    comparison=activation_comparison(parser.parse_args(argv).extra)
    out.mkdir(exist_ok=True,parents=True)
    c=Canvas(str(out/"C4_defense.pdf"),pagesize=(960,540))
    c.setAuthor("Команда C4")
    c.setTitle("Гроккинг на модульном сложении • C4")
    def label(x,y,t,size=16,color=ink,face="bold"):
        assert c.stringWidth(t,face,size)+x<954,t
        c.setFillColor(colors.HexColor(color))
        c.setFont(face,size)
        c.drawString(x,y,t)
    blocks=Path("report/DEFENSE.md").read_text().split("\n## ")[1:]
    assert len(blocks)==11
    for block in blocks:
        head,fig,lead=block.splitlines()[:3]
        n,time,title=head.split(" | ")
        stat,note=lead[2:].split(" | ")
        if fig=="!activation42" and 42 in comparison:
            fig="!activation_current42"
            raw,clip=comparison[42][-2:]
            stat="Повторные выходы выше 0,1"
            counts=["н/д" if r["exits"] is None else str(r["exits"]) for r in (raw,clip)]
            note=f"Сид 42, без ограничения — {counts[0]}, с ограничением нормы до 1 — {counts[1]}. Сетка измерений — 250 шагов."
        label(40,504,"C4    /    GROKKING     •     NANDA ET AL.  2023",13,teal)
        label(780,504,f"{time}     /     {n}",13,muted)
        label(40,450,title,34)
        if fig in ("!schedule","!activation42"):
            if fig=="!activation42":
                with (src/"table_activation.csv").open() as f:
                    rows=[r for r in csv.reader(f) if r[1].startswith("square")]
                label(40,404,"Квадрат с ограничением нормы градиента и без него",21,muted)
                data=[["Сид","Лимит","T_test","Возвраты","Пик loss"]]+[
                    [r[0],"1" if r[1]=="square_clip1" else "нет",r[2],*r[4:6]] for r in rows]
            else:
                with (src/"table_lr.csv").open() as f:
                    rows=list(csv.reader(f))[1:]
                label(40,404,"Шаг достижения Test Loss ≤ 0,1 при двух расписаниях",21,muted)
                data=[["Сид","Разогрев","Constant","Cosine","Сдвиг"]]+[r[:5] for r in rows]
            for i,row in enumerate(data):
                y=365-i*min(45,215/len(data))
                c.setFillColor(colors.HexColor(ink if i==0 else "#edf5f5"))
                c.rect(40,y-8,880,min(43,215/len(data)-1),fill=1,stroke=0)
                for j,v in enumerate(row):
                    label(57+j*174,y,v,17,"#ffffff" if not i else teal)
        elif fig=="!poly":
            with (src/"table_poly.csv").open() as f:
                rows=list(csv.reader(f))
            for i,row in enumerate(rows):
                y=399-i*31
                c.setFillColor(colors.HexColor(ink if i==0 else
                    "#ccf2e7" if float(row[3])>float(row[4]) else "#edf5f5"))
                c.rect(40,y-8,880,29,fill=1,stroke=0)
                for x,v in zip((55,143,245,380,550,690,835),row):
                    label(x,y,v,16,"#ffffff" if not i else teal)
        elif fig in ("!control","!verdict"):
            if fig=="!control":
                with (src/"table_control.csv").open() as f:
                    rows=list(csv.reader(f))
                rows[0]=["Балл","K","Test, %","После, %","Test Loss","После, CE"]
                label(48,387,"Проекция искусственных логитов на частоты суммы",21,muted)
            else:
                rows=[["Проверка","Результат"],["Итоговая точность 100%","5 из 5"],["Опережение ≥ 1 500 шагов","2 из 5"],["Опережение ≥ 2 000 шагов","0 из 5"]]
            for i,row in enumerate(rows):
                y=337-i*56 if fig=="!control" else 370-i*56
                c.setFillColor(colors.HexColor(ink if i==0 else "#edf5f5"))
                c.rect(40,y-15,880,53,fill=1,stroke=0)
                for j,v in enumerate(row):
                    label(57+j*880/len(row),y,v,17 if not i else 22,"#ffffff" if not i else teal)
        else:
            c.drawImage(f"report/results/figures/{fig[1:]}.png",45,134,870,310,mask="auto",preserveAspectRatio=True)
        c.setFillColor(colors.HexColor(ink))
        c.rect(0,0,960,126,fill=1,stroke=0)
        label(40,82,stat,25,"#89e6cd")
        p=paragraph(note,18,"#ffffff")
        _,h=p.wrap(880,70)
        assert h<70
        p.drawOn(c,40,65-h)
        c.showPage()
    c.save()


if __name__=="__main__":
    main()
