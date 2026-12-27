#pragma once

// Independent scalar reference for the experimental Arms-inspired simulator.
// Include after the common definitions of State, the field and action enums, and end_ms.

#include <algorithm>
#include <cstdint>

// Processes one event. Returns false, leaving the state untouched, once the fight is over.
template<bool skip_idle>
inline bool scalar_step( State& s )
{
  // Ties go to the swing. The decision then runs on the next step at the same time.
  const bool is_swing = s[ Swing ] <= s[ Ready ];
  const int now = is_swing ? s[ Swing ] : s[ Ready ];
  if ( now >= end_ms )
    return false;

  s[ Now ] = now;

  // xorshift32, only consumed by attacks so scheduler choices cannot change rolls.
  std::uint32_t rng = static_cast<std::uint32_t>( s[ Rng ] );
  rng ^= rng << 13;
  rng ^= rng >> 17;
  rng ^= rng << 5;


  const bool crit = ( rng & 0xFFu ) < 64u;

  int action = Idle;
  int damage = 0;

  if ( is_swing )
  {
    action = Auto;
    damage = 100;
    s[ Rage ] = s[ Rage ] + 20 > 100 ? 100 : s[ Rage ] + 20;
    s[ Swing ] += 3000;
    if ( ( ( rng >> 8 ) & 0xFFu ) < 32u )
      s[ Proc ] = now + 10000;
  }
  else
  {
    const int rage = s[ Rage ];
    const bool free = s[ Proc ] > now;
    const bool phase = now >= 195000;

    if ( free || ( phase && rage > 40 ) )
      action = Execute;
    else if ( !phase && s[ MS ] <= now && rage >= 30 )
      action = Mortal;
    else if ( s[ OP ] <= now )
      action = Overpower;
    else if ( phase && rage >= 20 )
      action = Execute;
    else if ( !phase && rage >= 20 )
      action = Slam;

    switch ( action )
    {
      case Execute:
      {
        const int spent = rage < 40 ? rage : 40;
        damage = 200 + ( free ? 40 : spent ) * 5;
        s[ Rage ] -= free ? 0 : spent;
        s[ Proc ] = 0;
        break;
      }
      case Mortal:
        damage = 350;
        s[ Rage ] -= 30;
        s[ MS ] = now + 6000;
        break;
      case Overpower:
        damage = 200;
        s[ OP ] = now + 9000;
        break;
      case Slam:
        damage = 150;
        s[ Rage ] -= 20;
        break;
      default:
        break;
    }

    // With less than 20 rage only a swing or an Overpower recharge
    // can unlock an action. All deadlines lie on the 250 ms grid.
    s[ Ready ] = action != Idle ? now + 1500 :
                 skip_idle ? std::min( s[ Swing ], s[ OP ] ) : now + 250;
  }

  if ( action != Idle ) s[ Rng ] = static_cast<int>( rng );
  s[ Damage ] += crit ? damage * 2 : damage;
  s[ Last ] = action;
  return true;
}
