from PIL import Image,ImageDraw,ImageFont
from table import *
folder=Path('night/reports');colors=['#49566B','#CE7332','#3974B9','#008677','#793E9A'];dark='#132946'
def font(n,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',n)
def layout(title,sub,h=810):
 im=Image.new('RGB',(1660,h),'white');d=ImageDraw.Draw(im);d.text((42,24),title,font=font(46,True),fill=dark);d.text((44,87),sub,font=font(31),fill=dark);return im,d

def compare():
 im,d=layout('Какая часть выигрыша зависит от критерия?','Изменение вероятности успеха, п.п. • 600 общих задач • интервалы только по задачам',915)
 X=lambda v:750+v*1430
 for a in range(-20,61,10):
    x=X(a/100);d.line((x,168,x,827),fill=dark if not a else '#D6DBE6',width=3);d.text((x,155),str(a),anchor='ms',font=font(27),fill=dark)
 for i,name in enumerate(['3073','3074','3072','lewm']):
    y=250+i*165;d.text((40,y),'SADL '+name if i<3 else 'LeWM*',anchor='lm',font=font(32,True),fill=dark)
    h=np.load(runs/name/'s5.npz')['hit'];vals=contrast(h)
    for j,(key,label,color) in enumerate(zip(['B-A','D-C','interaction'],['L2','SFA','Разность'],[colors[1],colors[3],colors[4]])):
        v=vals[key];m,l,r=interval(v)
        if j==2 and i<2:l,r=np.percentile(v[draws(len(v))].mean(1),[1.25,98.75])
        row=y+42*(j-1);d.text((258,row),label,anchor='lm',font=font(27),fill=color);d.line((X(l),row,X(r),row),width=6,fill=color);d.ellipse((X(m)-11,row-11,X(m)+11,row+11),fill=color);d.text((X(r)+13,row),f'{m*100:+.1f}',anchor='lm',font=font(28,True),fill=color)
 d.text((40,853),'Разность = (D−C)−(B−A). Для двух новых разностей ДИ 97,5%, иначе 95%.  * Прокси нормировки.',font=font(29),fill=dark);im.save(folder/'models.png')

def distance():
 im,d=layout('Как меняется эффект с длиной маршрута','По 100 пар на полосу • везде 150 шагов • вертикальные отрезки — парные 95% ДИ',1100)
 X=lambda j:150+174*j
 for j,lab in enumerate(['A  L2','B  L2 + R','C  SFA','D  SFA + R','Взаимодействие']):d.text((115+295*j,148),lab,font=font(31,True),fill=colors[j])
 z=np.load(runs/'distance/s5.npz');stats=[contrast(v) for v in np.split(z['hit'],9)]
 for start,low,high,step,scale,keys in [(225,0,100,20,3.6,list('ABCD')),(670,-40,60,20,3.1,['interaction'])]:
    Y=lambda v:start+(high-v)*scale
    for v in range(low,high+1,step):
        y=Y(v);d.text((91,y),str(v),anchor='rm',font=font(27),fill=dark);d.line((112,y,1610,y),fill=dark if not v else '#D6DBE6',width=2)
    for key in keys:
        index=4 if key=='interaction' else 'ABCD'.index(key);color=colors[index];pts=[]
        for j,vals in enumerate(stats):
            mean,l,r=np.array(interval(vals[key]))*100;x=X(j)+(index-1.5)*9 if index<4 else X(j);y=Y(mean);pts.append((x,y));d.line((x,Y(l),x,Y(r)),width=3,fill=color);d.ellipse((x-9,y-9,x+9,y+9),fill=color)
        d.line(pts,width=5,fill=color)
 for j in range(9):d.text((X(j),1013),f'{25+25*j}–{50+25*j}',anchor='mm',font=font(27),fill=dark)
 d.text((820,1064),'Вверху — успех, %. Внизу — взаимодействие, п.п. По горизонтали — длина пути, пиксели.',anchor='mm',font=font(29),fill=dark);im.save(folder/'bands.png')
if __name__=='__main__':compare();distance()
