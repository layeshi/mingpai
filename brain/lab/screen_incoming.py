"""Development-only arm matching on legal incoming tile samples."""
from screen_balance import screen
from screen_endgame import option
def incoming(k):
    p=option(11,10,30,30,50,0,25,30,5)
    p[0]=k
    return p
if __name__=='__main__':
    screen("pairs13","sc",180280000,1536,["B14",incoming(100),incoming(1050),incoming(2050),incoming(2080)])
