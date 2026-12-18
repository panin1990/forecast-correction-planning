from charts import *
im,d=layout('Одна поправка, две линейки','Цель в начале координат. Пунктирная идея заменена стрелкой: синий прогноз сдвигается влево.'.replace('Пунктирная идея заменена стрелкой: ',''),650)
for x0,s,lab in [(115,1,'Обычная: выигрывает рыжий'),(950,.1,'Взвешенная: выигрывает синий')]:
 y0=495;d.line((x0,y0,x0+540,y0),fill=dark,width=3);d.line((x0,y0,x0,150),fill=dark,width=3)
 for x,y,co,label in [(3,4,colors[2],'до'),(1,4,colors[2],'после'),(2,0,colors[1],'второй план')]:
    X=x0+110*x;Y=y0-74*y*s;d.line((x0,y0,X,Y),fill=co,width=3);d.ellipse((X-10,Y-10,X+10,Y+10),fill=co);d.text((X,Y-32 if y else Y+36),label,font=font(26),anchor='mm',fill=co)
 y=y0-296*s;d.line((x0+330,y,x0+110,y),fill=colors[2],width=4);d.polygon([(x0+110,y),(x0+140,y-11),(x0+140,y+11)],fill=colors[2]);d.text((x0,580),lab,font=font(31,True),fill=dark)
im.save(folder/'example.png')
