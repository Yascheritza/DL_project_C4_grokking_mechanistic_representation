"""PDF styling shared by the report and the slides."""
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

width,height=A4
margin=43
area=width-2*margin
ink="#172f4a"
teal="#007765"
muted="#445972"
rust="#a5411d"
font=Path(matplotlib.get_data_path())/"fonts/ttf"
for role,filename in (("body","DejaVuSans"),("bold","DejaVuSans-Bold")):
    pdfmetrics.registerFont(TTFont(role,str(font/(filename+".ttf"))))


def paragraph(text,size=10,colour=ink,bold=False):
    return Paragraph(escape(text),ParagraphStyle("p",fontName="bold" if bold else "body",
                     fontSize=size,leading=size*1.36,textColor=colors.HexColor(colour)))


def draw_table(c,rows,y,scale):
    fs=8.5*scale
    n=len(rows[0])
    sizes=[max(pdfmetrics.stringWidth(str(r[j]),"bold" if i==0 else "body",fs) for i,r in enumerate(rows))+13
           for j in range(n)]
    if sum(sizes)<area:
        widths=[v+(area-sum(sizes))/n for v in sizes]
    else:
        widths=[area*v/sum(sizes) for v in sizes]
    tb=Table([[paragraph(str(x),fs,"#ffffff" if not i else ink,not i) for x in row] for i,row in enumerate(rows)],
             colWidths=widths)
    tb.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(ink)),
          ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#eff4f7"),colors.white]),
          ("LINEBELOW",(0,-1),(-1,-1),.6,colors.HexColor("#bbcbd5")),
          ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),3.7*scale),
          ("BOTTOMPADDING",(0,0),(-1,-1),3.7*scale)]))
    _,h=tb.wrap(area,height)
    if c:tb.drawOn(c,margin,y-h)
    return y-h-9*scale


def page(c,block,num,scale):
    title,tag,*lines=block.strip().splitlines()
    y=height-45
    if c:
        c.bookmarkPage(str(num))
        c.addOutlineEntry(title[2:],str(num))
        c.setFillColor(colors.HexColor(teal))
        c.setFont("bold",9)
        c.drawString(margin,y,tag[1:].upper())
        c.setFillColor(colors.HexColor(muted))
        c.drawRightString(width-margin,y,"C4     /     GROKKING")
        c.setStrokeColor(colors.HexColor("#bed0d8"))
        c.line(margin,43,width-margin,43)
        c.setFont("body",8)
        c.drawString(margin,27,"Nanda et al.   /   Проверка воспроизводимости")
        c.drawRightString(width-margin,27,f"{num:02d}   /   14")
    y-=12
    lines=[title]+lines
    while lines:
        text=lines.pop(0).strip()
        if not text:
            continue
        if text.startswith("|"):
            rows=[]
            while True:
                rows.append([x.strip() for x in text.strip("|").split("|")])
                if not lines or not lines[0].startswith("|"):
                    break
                text=lines.pop(0)
            y=draw_table(c,rows,y,scale)
            continue
        indent=0
        if text.startswith("# "):p=paragraph(text[2:],21.5,ink,True)
        elif text.startswith("## "):p=paragraph(text[3:],12*scale,teal,True)
        elif text.startswith("~ "):p=paragraph(text[2:],8.6*scale,muted)
        elif text.startswith("> "):
            indent=12
            p=paragraph(text[2:],10.5*scale,ink,True)
        elif text.startswith("https"):
            p=paragraph(text,8.7*scale,teal)
        else:p=paragraph(text,10.15*scale)
        _,h=p.wrap(area-2*indent,height)
        if c:
            if indent:
                c.setFillColor(colors.HexColor("#e6f4f1"))
                c.rect(margin,y-h-15,area,h+15,fill=1,stroke=0)
                c.setFillColor(colors.HexColor(teal))
                c.rect(margin,y-h-15,3,h+15,fill=1,stroke=0)
            if text.startswith("https"):
                c.linkURL(text,(margin,y-h,width-margin,y),relative=0)
            p.drawOn(c,margin+indent,y-h-(7 if indent else 0))
        y-=h+8*scale+(15 if indent else 0)
    return y


